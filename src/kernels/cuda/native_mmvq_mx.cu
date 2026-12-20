// src/kernels/cuda/native_mmvq_mx.cu - native_mmvq for MXFP8 (type 46) and BF16 (type 30) rows on tensor cores, against
// the Q8_1 activations of every other native_mmvq type (see include/basalt/kernels/native_mmvq.hpp).
//
// The arithmetic of nvfp4_grouped_mma.cuh's MXFP8 experts (mx_tile_mma): a block of 8 or 16 weight rows, its 8 logical
// warps taking the rows' 32-value blocks u = w + 8 j in turn; each block is two k16 MMAs from zero on exact operands
// (E4M3 codes and int8 values as f16, or BF16 weights and int8 values as bf16), then added as (d_x d_w) times that to
// one of four fp32 chains (j mod 4). Each logical warp's chains are added as (c0 + c2) + (c1 + c3), the warps as
// ((w0 + w4) + (w2 + w6)) + ((w1 + w5) + (w3 + w7)). A 16-warp block pairs (c0, c2) on warps 0..7 and (c1, c3) on
// warps 8..15; a 32-warp block splits all four chains across four physical warps per logical warp (wp = 8 c + w). All
// variants replay the exact same tree, so every output is bitwise identical across warp counts, row block sizes, load
// widths, and column counts.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "mx_mma.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int kMxBlock = 132;   // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes
constexpr int kRowsPerBlock = 16;

template <int TY>
__host__ __device__ constexpr int64_t row_bytes(int n_in) {
    return TY == 46 ? (int64_t) n_in / 128 * kMxBlock : (int64_t) n_in * 2;
}

int device_sms(cudaStream_t stream) {
    static std::atomic<int> known[64];
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        // cudaStreamGetDevice is disallowed on a capturing stream (even under Relaxed mode) and invalidates the
        // capture; fall through to cudaGetDevice while capturing.
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = -1;
            }
        } else if (ce != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    if (dev < 0 || dev >= 64) return 0;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            v = sms;
        } else {
            (void) cudaGetLastError();
            v = -1;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Read-only weight load for MXFP8: wide blocks (16 or 32 warps, >= 4 superblocks per step) add a 256B L2 prefetch
// hint on the read-only path (without evict_first, so resident L2 data for adjacent kernels is not displaced); 8-warp
// blocks keep plain __ldg to avoid L2 over-fetching across high concurrent row counts.
template <int WPB>
__device__ __forceinline__ uint32_t ld_mx_u32(const void* p) {
    if constexpr (WPB >= 16) {
        uint32_t v;
        asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
        return v;
    } else {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
}
#endif

/// Stage: rows [row0, row0 + RPB) of `w_base` times columns [col0, col0 + 8 CT) of `x_base` (column c at
/// `x_base + c * x_col_words`), written to `y_base + (col0 + col) * y_col_stride + row0 + row`.
/// WPB is 8 (4 chains/warp), 16 (2 chains/warp), or 32 (1 chain/warp); RPB is 8 or 16 rows/block.
/// BF16_U4 uses 16-byte cache-streaming loads for BF16. GATHER: the block's rows are w_base's rows gather[row0 + i]
/// (written at row0 + i as before), each the bits it has in place.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, bool GATHER = false>
__device__ __forceinline__ void mx_mmvq_stage(const uint8_t* __restrict__ w_base, const uint32_t* __restrict__ x_base,
                                              float* __restrict__ y_base, int n_in, int ncols, int64_t x_col_words,
                                              int64_t y_col_stride, int row0, int col0, int tid, float* s_part,
                                              const int* __restrict__ gather = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WPB == 8 || WPB == 16 || WPB == 32);
    static_assert(RPB == 8 || RPB == 16);
    constexpr int kThreads = 32 * WPB;
    constexpr int kChains = 32 / WPB;
    constexpr int kQ = RPB == 16 ? 4 : 2;
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wp_lo = wp & 7, wp_hi = wp >> 3;
    const int nb = n_in / 32;
    const int64_t rb = row_bytes<TY>(n_in);
    const uint8_t* wra = w_base + (int64_t) (GATHER ? gather[row0 + g] : row0 + g) * rb;
    const uint8_t* wrb = GATHER ? w_base + (int64_t) gather[row0 + 8 + g] * rb : wra + 8 * rb;
    // the thread's activation columns: B fragment column 8 ct + g, C fragment columns 8 ct + 2 t and the next
    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g, c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = cg < ncols ? x_base + (int64_t) cg * x_col_words : nullptr;
        x0[ct] = c0 < ncols ? x_base + (int64_t) c0 * x_col_words : nullptr;
        x1[ct] = c0 + 1 < ncols ? x_base + (int64_t) (c0 + 1) * x_col_words : nullptr;
    }
    float acc[CT][kChains][kQ] = {};
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int src0 = (g << 2) | (t >> 1), src1 = src0 | 2;
#pragma unroll 4
    for (int m = 0; m < (nb + WPB - 1) / WPB; ++m) {
        const int u = wp + WPB * m;
        if (u >= nb) break;   // warp-uniform: the warps past the row's last block
        const int s = kChains == 1 ? 0 : (m & (kChains - 1));
        uint32_t a0[4], a1[4];
        float dwa = 1.0f, dwb = 1.0f;
        if constexpr (TY == 46) {
            const uint8_t* ba = wra + (u >> 2) * kMxBlock;
            const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
            const uint32_t wa0 = ld_mx_u32<WPB>(qa);
            const uint32_t wa1 = ld_mx_u32<WPB>(qa + 16);
            a0[0] = mxmma::e4m3x2_half2(wa0);
            a0[2] = mxmma::e4m3x2_half2(wa0 >> 16);
            a1[0] = mxmma::e4m3x2_half2(wa1);
            a1[2] = mxmma::e4m3x2_half2(wa1 >> 16);
            // Keep the 4-byte UE8M0 header on read-only L1 (__ldg): 4 warps share each superblock's header.
            dwa = mxmma::ue8m0_f32(__ldg(ba + (u & 3)));
            if constexpr (RPB == 16) {
                const uint8_t* bb = wrb + (u >> 2) * kMxBlock;
                const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
                const uint32_t wb0 = ld_mx_u32<WPB>(qb);
                const uint32_t wb1 = ld_mx_u32<WPB>(qb + 16);
                a0[1] = mxmma::e4m3x2_half2(wb0);
                a0[3] = mxmma::e4m3x2_half2(wb0 >> 16);
                a1[1] = mxmma::e4m3x2_half2(wb1);
                a1[3] = mxmma::e4m3x2_half2(wb1 >> 16);
                dwb = mxmma::ue8m0_f32(__ldg(bb + (u & 3)));
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        } else if constexpr (BF16_U4) {   // four lanes read 64 contiguous bytes via 16-byte streaming loads, then shuffle
            const uint4 qa = ld_cs_u4(wra + 64 * u + 16 * t);
            const uint32_t a0_lo_x = __shfl_sync(0xffffffffu, qa.x, src0);
            const uint32_t a0_lo_y = __shfl_sync(0xffffffffu, qa.y, src0);
            const uint32_t a0_hi_x = __shfl_sync(0xffffffffu, qa.z, src0);
            const uint32_t a0_hi_y = __shfl_sync(0xffffffffu, qa.w, src0);
            const uint32_t a1_lo_x = __shfl_sync(0xffffffffu, qa.x, src1);
            const uint32_t a1_lo_y = __shfl_sync(0xffffffffu, qa.y, src1);
            const uint32_t a1_hi_x = __shfl_sync(0xffffffffu, qa.z, src1);
            const uint32_t a1_hi_y = __shfl_sync(0xffffffffu, qa.w, src1);
            a0[0] = (t & 1) ? a0_hi_x : a0_lo_x; a0[2] = (t & 1) ? a0_hi_y : a0_lo_y;
            a1[0] = (t & 1) ? a1_hi_x : a1_lo_x; a1[2] = (t & 1) ? a1_hi_y : a1_lo_y;
            if constexpr (RPB == 16) {
                const uint4 qb = ld_cs_u4(wrb + 64 * u + 16 * t);
                const uint32_t b0_lo_x = __shfl_sync(0xffffffffu, qb.x, src0);
                const uint32_t b0_lo_y = __shfl_sync(0xffffffffu, qb.y, src0);
                const uint32_t b0_hi_x = __shfl_sync(0xffffffffu, qb.z, src0);
                const uint32_t b0_hi_y = __shfl_sync(0xffffffffu, qb.w, src0);
                const uint32_t b1_lo_x = __shfl_sync(0xffffffffu, qb.x, src1);
                const uint32_t b1_lo_y = __shfl_sync(0xffffffffu, qb.y, src1);
                const uint32_t b1_hi_x = __shfl_sync(0xffffffffu, qb.z, src1);
                const uint32_t b1_hi_y = __shfl_sync(0xffffffffu, qb.w, src1);
                a0[1] = (t & 1) ? b0_hi_x : b0_lo_x; a0[3] = (t & 1) ? b0_hi_y : b0_lo_y;
                a1[1] = (t & 1) ? b1_hi_x : b1_lo_x; a1[3] = (t & 1) ? b1_hi_y : b1_lo_y;
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        } else {   // values 4 t .. 4 t + 3 and 16 + 4 t .. as bf16 pairs
            const uint2 va0 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 4 * t)));
            const uint2 va1 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 16 + 4 * t)));
            a0[0] = va0.x; a0[2] = va0.y;
            a1[0] = va1.x; a1[2] = va1.y;
            if constexpr (RPB == 16) {
                const uint2 vb0 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 4 * t)));
                const uint2 vb1 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 16 + 4 * t)));
                a0[1] = vb0.x; a0[3] = vb0.y;
                a1[1] = vb1.x; a1[3] = vb1.y;
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        }
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform: the column tiles past the call's columns
            const uint32_t q0 = xg[ct] ? __ldg(xg[ct] + 9 * u + 1 + t) : 0u;
            const uint32_t q1 = xg[ct] ? __ldg(xg[ct] + 9 * u + 5 + t) : 0u;
            const float d0 = x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
            const float d1 = x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
            float c[4];
            if constexpr (TY == 46) {
                uint32_t b00, b01, b10, b11;
                mxmma::s8x4_half2(q0, b00, b01);
                mxmma::s8x4_half2(q1, b10, b11);
                mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
                mxmma::mma_f16_k16(c, a1, b10, b11, c);
                acc[ct][s][0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[ct][s][0]);
                acc[ct][s][1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[ct][s][1]);
                if constexpr (RPB == 16) {
                    acc[ct][s][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[ct][s][2]);
                    acc[ct][s][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[ct][s][3]);
                }
            } else {
                mxmma::mma_bf16_k16(c, a0, mxmma::s8x2_bf16x2(q0), mxmma::s8x2_bf16x2(q0 >> 16), kZero);
                mxmma::mma_bf16_k16(c, a1, mxmma::s8x2_bf16x2(q1), mxmma::s8x2_bf16x2(q1 >> 16), c);
                acc[ct][s][0] = __fmaf_rn(d0, c[0], acc[ct][s][0]);
                acc[ct][s][1] = __fmaf_rn(d1, c[1], acc[ct][s][1]);
                if constexpr (RPB == 16) {
                    acc[ct][s][2] = __fmaf_rn(d0, c[2], acc[ct][s][2]);
                    acc[ct][s][3] = __fmaf_rn(d1, c[3], acc[ct][s][3]);
                }
            }
        }
    }
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform
        if (ct > 0) __syncthreads();
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            const int col = 2 * t + (q & 1), row = 8 * (q >> 1) + g;
            float val;
            if constexpr (WPB == 8) {
                const float u0 = __fadd_rn(acc[ct][0][q], acc[ct][2][q]);
                const float u1 = __fadd_rn(acc[ct][1][q], acc[ct][3][q]);
                val = __fadd_rn(u0, u1);
            } else if constexpr (WPB == 16) {
                val = __fadd_rn(acc[ct][0][q], acc[ct][1][q]);
            } else {
                val = acc[ct][0][q];
            }
            s_part[(col * RPB + row) * (WPB + 1) + wp_hi * 8 + wp_lo] = val;
        }
        __syncthreads();
        for (int idx = tid; idx < 8 * RPB; idx += kThreads) {
            const int row = idx & (RPB - 1), col = idx / RPB;
            if (col0 + 8 * ct + col >= ncols) continue;
            const float* p = s_part + (col * RPB + row) * (WPB + 1);
            float wv[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if constexpr (WPB == 8) {
                    wv[w] = p[w];
                } else if constexpr (WPB == 16) {
                    wv[w] = __fadd_rn(p[w], p[8 + w]);
                } else {
                    const float u0 = __fadd_rn(p[w], p[16 + w]);
                    const float u1 = __fadd_rn(p[8 + w], p[24 + w]);
                    wv[w] = __fadd_rn(u0, u1);
                }
            }
            const float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
            const float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
            y_base[(int64_t) (col0 + 8 * ct + col) * y_col_stride + row0 + row] = __fadd_rn(r0, r1);
        }
    }
#else
    (void) w_base; (void) x_base; (void) y_base; (void) n_in; (void) ncols;
    (void) x_col_words; (void) y_col_stride; (void) row0; (void) col0; (void) tid; (void) s_part; (void) gather;
    __trap();
#endif
}

/// Rows [RPB * blockIdx.x, + RPB) times columns [8 CT blockIdx.y, + 8 CT) of the Q8_1 activations X (column c's blocks at
/// X + 9 c (n_in / 32) words). TY 46: block_mxfp8 rows; TY 30: BF16 rows.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, int Width = 0>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                           float* __restrict__ Y, int n_in, int n_out, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    if constexpr (Width) n_in = Width;
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, BF16_U4, RPB>(W, X, Y, n_in, ncols, x_col_words, (int64_t) n_out,
                                             (int) blockIdx.y * RPB, (int) blockIdx.x * 8 * CT, (int) threadIdx.x,
                                             s_part);
}

/// Two equal-shape matrices sharing one Q8_1 input: blockIdx.y selects matrix 0 or 1, blockIdx.z the column tile.
template <int TY, int CT, int WPB, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_pair_kernel(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1, const uint32_t* __restrict__ X,
    float* __restrict__ Y0, float* __restrict__ Y1, int n_in, int n_out, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const uint8_t* W = blockIdx.y == 0 ? W0 : W1;
    float* Y = blockIdx.y == 0 ? Y0 : Y1;
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, false, RPB>(W, X, Y, n_in, ncols, x_col_words, (int64_t) n_out,
                                           (int) blockIdx.x * RPB, (int) blockIdx.z * 8 * CT, (int) threadIdx.x,
                                           s_part);
}

/// Block-diagonal grouped variant: group blockIdx.y, rows [RPB * blockIdx.x, + RPB), columns [8 CT blockIdx.z, + 8 CT).
template <int TY, int CT, int WPB = 8, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_grouped_kernel(const uint8_t* __restrict__ W,
                                                                   const uint32_t* __restrict__ X,
                                                                   float* __restrict__ Y, int n_in, int n_out,
                                                                   int n_groups, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const int grp = (int) blockIdx.y;
    const int64_t rb = row_bytes<TY>(n_in);
    const int64_t group_x_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, false, RPB>(W + (int64_t) grp * n_out * rb, X + (int64_t) grp * group_x_words,
                                           Y + (int64_t) grp * n_out, n_in, ncols, (int64_t) n_groups * group_x_words,
                                           (int64_t) n_groups * n_out, (int) blockIdx.x * RPB,
                                           (int) blockIdx.z * 8 * CT, (int) threadIdx.x, s_part);
}

/// Listed rows: column blockIdx.y's rows list[c * cap + i] for i < count[c] (16 a block), their logits into
/// y[c * cap + i]. The list is padded with valid rows to a multiple of 16.
__global__ void __launch_bounds__(512) mx_mmvq_rows_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                           int n_in, const int* __restrict__ list,
                                                           const int* __restrict__ count, int cap, float* __restrict__ Y) {
    __shared__ float s_part[8 * 16 * (16 + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const int c = (int) blockIdx.y, row0 = (int) blockIdx.x * 16;
    if (row0 >= count[c]) return;   // block-uniform
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<46, 1, 16, false, 16, true>(W, X + (int64_t) c * x_col_words, Y + (int64_t) c * cap, n_in, 1,
                                              x_col_words, 0, row0, 0, (int) threadIdx.x, s_part, list + (int64_t) c * cap);
}

template <int TY>
void launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % (TY == 46 ? 128 : 32) != 0)
        throw std::invalid_argument(TY == 46 ? "native MXFP8 MMVQ requires n_in a positive multiple of 128"
                                             : "native BF16 MMVQ requires n_in a positive multiple of 32");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 / BF16 MMVQ requires n_out a multiple of 16");
    if (ncols <= 0) throw std::invalid_argument("native MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 / BF16 MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb = n_in / 32;
    const dim3 grid((unsigned) y_tiles, (unsigned) row_blocks);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if constexpr (TY == 46) {
        const int sms = device_sms(s);
        const int blocks = row_blocks * y_tiles;
        // Wave-fit warp and row-block selection from SM count and K length:
        // - <= sms/4 blocks with long K (ct==1): 8 rows/block x 32 warps doubles active SM occupancy.
        // - <= sms blocks with long K: 32 warps/block fills a single wave at 1 block/SM.
        // - <= 2*sms blocks (nb>=48) or multi-wave rows of nb>=96: 16 warps/block fits 2 blocks/SM in one wave and
        //   widens contiguous per-row bursts without spilling into a partial 32-warp tail wave (a [18432 x 3072] at
        //   T=1: 41.0 -> 38.9 us; [3072 x 1536]: 8.2 -> 6.1 us; a [262144 x 3072] head: 537 -> 500 us).
        const bool narrow_32w = ct == 1 && nb >= 128 && sms > 0 && blocks <= sms / 4;
        const bool wide_32w = ct <= 2 && nb >= 128 && sms > 0 && blocks <= sms;
        const bool mid_16w = ct <= 2 && sms > 0 && ((blocks <= 2 * sms && nb >= 48) || nb >= 96);
        if (ct == 1) {
            if (narrow_32w) {
                const dim3 grid8((unsigned) y_tiles, (unsigned) (n_out / 8));
                launch_pdl(mx_mmvq_kernel<46, 1, 32, false, 8>, grid8, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (wide_32w) {
                launch_pdl(mx_mmvq_kernel<46, 1, 32, false, 16>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w && n_out == 3072 && n_in == 1536) {
                // Three full iterations for the short output projection.
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16, 1536>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w && n_out == 3072 && (n_in == 12288 || (n_in == 4096 && ncols <= 4))) {
                // Spread longer rows over more blocks without changing which warps sum a row.
                const dim3 grid8((unsigned) y_tiles, (unsigned) (n_out / 8));
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 8>, grid8, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w && n_in == 3072) {
                // Six full iterations per warp. Keep the same two accumulation chains and reduction.
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16, 3072>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w) {
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else {
                launch_pdl(mx_mmvq_kernel<46, 1, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            }
        } else if (ct == 2) {
            if (wide_32w) {
                launch_pdl(mx_mmvq_kernel<46, 2, 32, false, 16>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w) {
                launch_pdl(mx_mmvq_kernel<46, 2, 16, false, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else {
                launch_pdl(mx_mmvq_kernel<46, 2, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            }
        } else {
            launch_pdl(mx_mmvq_kernel<46, 4, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        }
    } else {
        const bool aligned16 = (reinterpret_cast<uintptr_t>(weights) & 15) == 0;
        if (ct == 1) {
            if (aligned16 && nb >= 128)
                launch_pdl(mx_mmvq_kernel<30, 1, 32, true>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            else if (aligned16)
                launch_pdl(mx_mmvq_kernel<30, 1, 8, true>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            else
                launch_pdl(mx_mmvq_kernel<30, 1, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        } else if (ct == 2) {
            if (aligned16)
                launch_pdl(mx_mmvq_kernel<30, 2, 8, true>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            else
                launch_pdl(mx_mmvq_kernel<30, 2, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        } else {
            launch_pdl(mx_mmvq_kernel<30, 4, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 / BF16 MMVQ launch: ") + cudaGetErrorString(e));
}

template <int TY>
void launch_pair(const void* weights0, const void* weights1, const void* x_q8_1, float* y0, float* y1, int n_in,
                 int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ requires n_out a multiple of 16");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 paired MMVQ requires ncols > 0");
    if (!weights0 || !weights1 || !x_q8_1 || !y0 || !y1 || (reinterpret_cast<uintptr_t>(weights0) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(weights1) & 7) != 0 || (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(y0) & 3) != 0 || (reinterpret_cast<uintptr_t>(y1) & 3) != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb = n_in / 32;
    const auto s = static_cast<cudaStream_t>(stream);
    const int sms = device_sms(s);
    const int blocks = 2 * row_blocks * y_tiles;
    const bool wide_32w = ct <= 2 && nb >= 128 && sms > 0 && blocks <= sms;
    const bool mid_16w = ct <= 2 && sms > 0 && ((blocks <= 2 * sms && nb >= 48) || nb >= 96);
    const dim3 grid((unsigned) row_blocks, 2u, (unsigned) y_tiles);
    const auto* w0 = static_cast<const uint8_t*>(weights0);
    const auto* w1 = static_cast<const uint8_t*>(weights1);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    if (ct == 1) {
        if (wide_32w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 32>, grid, dim3(1024), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else if (mid_16w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 16>, grid, dim3(512), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    } else if (ct == 2) {
        if (wide_32w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 32>, grid, dim3(1024), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else if (mid_16w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 16>, grid, dim3(512), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    } else {
        launch_pdl(mx_mmvq_pair_kernel<TY, 4, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("native MXFP8 paired MMVQ launch: ") + cudaGetErrorString(e));
}

template <int TY>
void launch_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_groups, int ncols,
                    void* stream) {
    if (n_in <= 0 || n_in % (TY == 46 ? 128 : 32) != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_out a multiple of 16");
    if (n_groups <= 0 || n_groups > 65535)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_groups in 1..65535");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 grouped MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const dim3 grid((unsigned) (n_out / kRowsPerBlock), (unsigned) n_groups,
                    (unsigned) ((ncols + 8 * ct - 1) / (8 * ct)));
    const dim3 threads(256);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ct == 1) launch_pdl(mx_mmvq_grouped_kernel<TY, 1>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    else if (ct == 2) launch_pdl(mx_mmvq_grouped_kernel<TY, 2>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    else launch_pdl(mx_mmvq_grouped_kernel<TY, 4>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 grouped MMVQ launch: ") + cudaGetErrorString(e));
}

// ---- prompt-width MXFP8 on sm_89's plain e4m3 tensor cores ---------------------------------------------------------
// Tile: 32 tokens x 128 weight rows per CTA, eight warps (two 16-token halves, four 32-row quarters). Each 128-K stage
// stages the MXFP8 activation codes/scales and the block_mxfp8 weight codes/scales in shared memory; each k32 MMA is
// multiplied by its block's two UE8M0 scales and added in fp32. This replaces the q8_1 fallback's f16 MMA on prompt
// widths, where weights are reused across the CTA's tokens.
#if BASALT_CUDA_CC >= 89
__device__ __forceinline__ void mma_e4m3_f32(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
constexpr int kPromptTokens = 32, kPromptRows = 128;
constexpr int kPromptStride = 132;   // 128 codes + 4 bytes of padding: rows spread across banks

template <bool RELU2>
__global__ void __launch_bounds__(256) mxfp8_prompt_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ A,
                                                          float* __restrict__ Y, uint8_t* __restrict__ R2, int n_in,
                                                          int n_out, int ncols, float cap) {
    pdl_launch_dependents();
    pdl_wait();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const int g = lane >> 2, t = lane & 3;
    const int tok0 = (int) blockIdx.x * kPromptTokens, row0 = (int) blockIdx.y * kPromptRows;
    const int tbase = warp_m * 16, wbase = warp_n * 32;
    const int nkt = n_in / 128;
    const size_t a_scale_off = ((size_t) ncols * (size_t) n_in + 15) & ~(size_t) 15;
    const uint8_t* a_codes = A;
    const uint8_t* a_scales = A + a_scale_off;
    __shared__ __align__(16) uint8_t sa[kPromptTokens][kPromptStride];
    __shared__ __align__(16) uint8_t sw[kPromptRows][kPromptStride];
    __shared__ uint32_t sas[kPromptTokens];
    __shared__ uint32_t sws[kPromptRows];
    float acc[4][4] = {};
    for (int kt = 0; kt < nkt; ++kt) {
        // 32 tokens x 32 code words
        for (int i = tid; i < kPromptTokens * 32; i += 256) {
            const int r = i >> 5, w = i & 31, tr = tok0 + r;
            const uint32_t v = tr < ncols ? *reinterpret_cast<const uint32_t*>(a_codes + (size_t) tr * n_in + kt * 128 + 4 * w) : 0u;
            *reinterpret_cast<uint32_t*>(&sa[r][4 * w]) = v;
        }
        if (tid < kPromptTokens) {
            const int tr = tok0 + tid;
            sas[tid] = tr < ncols ? *reinterpret_cast<const uint32_t*>(a_scales + (size_t) tr * (n_in >> 5) + kt * 4) : 0u;
        }
        // 128 weight rows x 33 words: the scale word then 128 code bytes
        for (int i = tid; i < kPromptRows * 33; i += 256) {
            const int r = i / 33, c = i - r * 33, wr = row0 + r;
            uint32_t v = 0u;
            if (wr < n_out)
                v = *reinterpret_cast<const uint32_t*>(W + ((size_t) wr * nkt + kt) * 132 + 4 * c);
            if (c == 0)
                sws[r] = v;
            else
                *reinterpret_cast<uint32_t*>(&sw[r][4 * (c - 1)]) = v;
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sa[tbase + g][ks * 32 + 4 * t]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sa[tbase + g + 8][ks * 32 + 4 * t]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sa[tbase + g][ks * 32 + 16 + 4 * t]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sa[tbase + g + 8][ks * 32 + 16 + 4 * t]);
            const float as0 = mxmma::ue8m0_f32((sas[tbase + g] >> (8 * ks)) & 0xffu);
            const float as1 = mxmma::ue8m0_f32((sas[tbase + g + 8] >> (8 * ks)) & 0xffu);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int wrow = wbase + j * 8 + g;
                const uint8_t* wr = sw[wrow];
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(wr + ks * 32 + 4 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(wr + ks * 32 + 16 + 4 * t);
                float c[4] = {0.f, 0.f, 0.f, 0.f};
                mma_e4m3_f32(c, a, b0, b1);
                const int wc0 = wbase + j * 8 + 2 * t, wc1 = wc0 + 1;
                const float bs0 = mxmma::ue8m0_f32((sws[wc0] >> (8 * ks)) & 0xffu);
                const float bs1 = mxmma::ue8m0_f32((sws[wc1] >> (8 * ks)) & 0xffu);
                acc[j][0] = __fmaf_rn(as0 * bs0, c[0], acc[j][0]);
                acc[j][1] = __fmaf_rn(as0 * bs1, c[1], acc[j][1]);
                acc[j][2] = __fmaf_rn(as1 * bs0, c[2], acc[j][2]);
                acc[j][3] = __fmaf_rn(as1 * bs1, c[3], acc[j][3]);
            }
        }
        __syncthreads();
    }
    if constexpr (!RELU2) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int tr = tok0 + tbase + g + 8 * half;
            if (tr >= ncols) continue;
            float* yr = Y + (size_t) tr * n_out + row0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int w0 = wbase + j * 8 + 2 * t;
                if (w0 < n_out) yr[w0] = acc[j][2 * half];
                if (w0 + 1 < n_out) yr[w0 + 1] = acc[j][2 * half + 1];
            }
        }
    } else {
        const size_t r_scale_off = ((size_t) ncols * (size_t) n_out + 15) & ~(size_t) 15;
        uint8_t* codes = R2;
        uint8_t* scales = R2 + r_scale_off;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int tr = tok0 + tbase + g + 8 * half;
            const bool live = tr < ncols && row0 + wbase < n_out;
            float v[8];
            float amax = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float yv = acc[j][2 * half + e];
                    const float cval = fmaxf(cap * tanhf(yv / cap), 0.f);
                    v[2 * j + e] = cval * cval;
                    amax = fmaxf(amax, v[2 * j + e]);
                }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            if (!live) continue;
            uint8_t sb = 0u;
            float inv = 0.f;
            if (amax > 0.f) {
                const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                e = max(-127, min(127, e));
                sb = (uint8_t) (e + 127);
                inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
            }
            uint8_t* row = codes + (size_t) tr * n_out + row0 + wbase + 2 * t;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                *reinterpret_cast<uint16_t*>(row + j * 8) = (uint16_t) __nv_cvt_float2_to_fp8x2(
                    make_float2(v[2 * j] * inv, v[2 * j + 1] * inv), __NV_SATFINITE, __NV_E4M3);
            if (t == 0) scales[(size_t) tr * (n_out >> 5) + (row0 + wbase) / 32] = sb;
        }
    }
}
#endif
}  // namespace

void native_mxfp8_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<46>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_mxfp8_mmvq_pair(const void* weights0, const void* weights1, const void* x_q8_1, float* y0, float* y1,
                            int n_in, int n_out, int ncols, void* stream) {
    launch_pair<46>(weights0, weights1, x_q8_1, y0, y1, n_in, n_out, ncols, stream);
}

void native_mxfp8_mmvq_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_groups,
                               int ncols, void* stream) {
    launch_grouped<46>(weights, x_q8_1, y, n_in, n_out, n_groups, ncols, stream);
}

void native_mxfp8_mmvq_rows(const void* weights, const void* x_q8_1, int n_in, const int* list, const int* count, int cap,
                            int ncols, float* y, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0 || cap <= 0 || cap % 16 != 0 || ncols <= 0)
        throw std::invalid_argument("native_mxfp8_mmvq_rows: n_in a multiple of 128, cap a multiple of 16");
    launch_pdl(mx_mmvq_rows_kernel, dim3((unsigned) (cap / 16), (unsigned) ncols), dim3(512), 0, (cudaStream_t) stream,
               (const uint8_t*) weights, (const uint32_t*) x_q8_1, n_in, list, count, cap, y);
}

#if BASALT_CUDA_CC >= 89
static void launch_prompt_mxfp8(const void* weights, const void* act, float* y, void* r2, int n_in, int n_out, int ncols,
                                float cap, bool relu2, void* stream) {
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* a = static_cast<const uint8_t*>(act);
    const dim3 grid((unsigned) ((ncols + kPromptTokens - 1) / kPromptTokens),
                    (unsigned) ((n_out + kPromptRows - 1) / kPromptRows));
    const auto s = static_cast<cudaStream_t>(stream);
    if (relu2)
        launch_pdl(mxfp8_prompt_kernel<true>, grid, dim3(256), 0, s, w, a, y, static_cast<uint8_t*>(r2), n_in, n_out, ncols, cap);
    else
        launch_pdl(mxfp8_prompt_kernel<false>, grid, dim3(256), 0, s, w, a, y, static_cast<uint8_t*>(r2), n_in, n_out, ncols, cap);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("native MXFP8 prompt product launch: ") + cudaGetErrorString(e));
}
#endif

void native_mxfp8_prompt_mmvq(const void* weights, const void* act, float* y, int n_in, int n_out, int ncols, void* stream) {
#if BASALT_CUDA_CC < 89
    (void) weights; (void) act; (void) y; (void) n_in; (void) n_out; (void) ncols; (void) stream;
    throw std::invalid_argument("native MXFP8 prompt product requires compute capability 8.9");
#else
    if (n_in <= 0 || n_in % 128 != 0 || n_out <= 0 || n_out % 16 != 0 || ncols <= 0)
        throw std::invalid_argument("native MXFP8 prompt product: n_in a positive multiple of 128, n_out of 16, ncols > 0");
    if (!weights || !act || !y) throw std::invalid_argument("native MXFP8 prompt product: null pointer");
    launch_prompt_mxfp8(weights, act, y, nullptr, n_in, n_out, ncols, 0.f, false, stream);
#endif
}

void native_mxfp8_prompt_relu2_mmvq(const void* weights, const void* act, void* relu2_act, int n_in, int n_out, int ncols,
                                    float cap, void* stream) {
#if BASALT_CUDA_CC < 89
    (void) weights; (void) act; (void) relu2_act; (void) n_in; (void) n_out; (void) ncols; (void) cap; (void) stream;
    throw std::invalid_argument("native MXFP8 prompt product requires compute capability 8.9");
#else
    if (n_in <= 0 || n_in % 128 != 0 || n_out <= 0 || n_out % 32 != 0 || ncols <= 0 || !(cap > 0.0f))
        throw std::invalid_argument("native MXFP8 prompt relu2: n_in a positive multiple of 128, n_out of 32, ncols > 0, cap > 0");
    if (!weights || !act || !relu2_act) throw std::invalid_argument("native MXFP8 prompt relu2: null pointer");
    launch_prompt_mxfp8(weights, act, nullptr, relu2_act, n_in, n_out, ncols, cap, true, stream);
#endif
}

void native_bf16_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<30>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

}  // namespace basalt::kernels
