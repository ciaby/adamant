# cmake/target_arch.cmake - the two things a build is for: a CPU architecture and the GPU compute capability
# (8.6 and 8.9 may be named together; 12.0 stands alone).
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   BASALT_ARM64    ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
#   BASALT_CUDA_CC  89 (Ada) or 86 (Ampere); 120 only with BASALT_BLACKWELL=ON. It follows
#                   CMAKE_CUDA_ARCHITECTURES, which defaults to 89; a mixed 86;89 build takes the Ada name,
#                   since nothing below 9.0 tells the two apart in the code.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" OR "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" MATCHES "^ARM64")
  set(BASALT_ARM64 ON)
else()
  set(BASALT_ARM64 OFF)
endif()

# _basalt_cuda_arch_default is set before project() when the caller named no architecture; compiler detection then
# fills in the default of nvcc itself, which is replaced here.
if(_basalt_cuda_arch_default)
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures" FORCE)
endif()

set(BASALT_CUDA_CC "")
set(_basalt_arch_bases "")
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "[-a].*$" "" _base "${_a}")     # 89-real / 89a are still 89
  if(NOT _base MATCHES "^(86|89|120)$" OR (NOT BASALT_BLACKWELL AND _base STREQUAL "120"))
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': Adamant builds for compute capability 8.9 or 8.6 only (add -DBASALT_BLACKWELL=ON for a 12.0 build of the upstream models)")
  endif()
  if(NOT _base IN_LIST _basalt_arch_bases)
    list(APPEND _basalt_arch_bases "${_base}")
  endif()
  if(NOT BASALT_CUDA_CC)
    set(BASALT_CUDA_CC ${_base})
  elseif(NOT _base STREQUAL BASALT_CUDA_CC AND NOT "${BASALT_CUDA_CC}${_base}" MATCHES "^(8689|8986)$")
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': one build carries one compute capability; 8.6 and 8.9 may be named together, 12.0 stands alone")
  endif()
endforeach()
# nothing below 9.0 tells 8.6 and 8.9 apart in the code, so a mixed build takes the Ada name
if(NOT BASALT_CUDA_CC STREQUAL "120" AND "89" IN_LIST _basalt_arch_bases)
  set(BASALT_CUDA_CC 89)
endif()
# the architecture of the targets that use the arch-specific instruction variants (Ada and Ampere have none)
if(BASALT_CUDA_CC STREQUAL "120")
  set(BASALT_CUDA_ARCH_A "120a-real")
else()
  set(BASALT_CUDA_ARCH_A "")
  foreach(_base IN LISTS _basalt_arch_bases)
    list(APPEND BASALT_CUDA_ARCH_A "${_base}-real")
  endforeach()
endif()
add_compile_definitions(BASALT_CUDA_CC=${BASALT_CUDA_CC})
# a mixed build's binaries carry both cards' code, so a device check accepts either (include/basalt/core/cuda_cc.hpp)
if("86" IN_LIST _basalt_arch_bases AND "89" IN_LIST _basalt_arch_bases)
  add_compile_definitions(BASALT_CUDA_MIXED=1)
endif()
# <cooperative_groups.h> without libcu++: its own type traits, and no <cuda/atomic>, which brings <chrono> and <format>
# into every kernel file that names a cluster.
add_compile_definitions($<$<COMPILE_LANGUAGE:CUDA>:_CG_LIMIT_INCLUDED_DEPENDENCIES>)
# CMake's finder looks in lib/x64 on Windows (3.31), and CUDA's windows-arm64 packages lay their import libraries in
# lib/arm64 beside it, so name the directory when the toolkit has one. A caller that named it is left alone.
if(BASALT_ARM64 AND WIN32 AND NOT CUDAToolkit_LIBRARY_DIR AND CMAKE_CUDA_COMPILER)
  get_filename_component(_basalt_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
  get_filename_component(_basalt_cuda_root "${_basalt_cuda_bin}" DIRECTORY)
  if(IS_DIRECTORY "${_basalt_cuda_root}/lib/arm64")
    set(CUDAToolkit_LIBRARY_DIR "${_basalt_cuda_root}/lib/arm64" CACHE PATH "CUDA's Windows Arm64 libraries")
  endif()
endif()
if(BASALT_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  basalt_arm64_global_flags()
  message(STATUS "basalt: Arm64, NEON CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
endif()
