#pragma once

namespace basalt::cuda_target {

// The compute capabilities this build carries; the only gate for accepting a device. An Ada/Ampere build accepts
// sm_89 and sm_86; a Blackwell build (-DBASALT_BLACKWELL=ON) carries sm_120 only.
constexpr bool supports(int device_major, int device_minor) {
#if BASALT_CUDA_CC == 120
    return device_major == 12 && device_minor == 0;
#else
    return device_major == 8 && (device_minor == 9 || device_minor == 6);
#endif
}

}  // namespace basalt::cuda_target
