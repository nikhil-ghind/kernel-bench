# kbench — transformer attention micro-benchmark harness.
#
# Builds the host harness unconditionally (CPU reference + perf_event profiling
# + ARM-over-UART comparison) and the CUDA kernels + standalone gpu_microbench
# only when a CUDA toolkit is detected. With no GPU, a stub is linked so the
# host tool still builds and the GPU rows are skipped at runtime.
cmake_minimum_required(VERSION 3.18)
project(kbench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

set(KBENCH_CUDA_ARCHS "80;86;89" CACHE STRING "CUDA architectures to target")

include_directories(${CMAKE_SOURCE_DIR}/host/include
                    ${CMAKE_SOURCE_DIR}/gpu/include)

# ---- Portable C++ core (config, protocol, serial, reference, perf, report) --
add_library(kbench_core STATIC
  host/src/config.cpp
  host/src/protocol.cpp
  host/src/serial.cpp
  host/src/reference.cpp
  host/src/perf_counters.cpp
  host/src/report.cpp
  host/src/mcu_client.cpp)

# ---- Optional CUDA backend --------------------------------------------------
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  message(STATUS "CUDA found (${CMAKE_CUDA_COMPILER}) — building GPU kernels")

  add_library(kbench_cuda STATIC
    gpu/kernels/attention_naive.cu
    gpu/kernels/attention_fused.cu
    gpu/kernels/attention_flash.cu
    gpu/src/launch.cu
    gpu/src/device_info.cu)
  set_target_properties(kbench_cuda PROPERTIES
    CUDA_ARCHITECTURES "${KBENCH_CUDA_ARCHS}"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)
  target_compile_options(kbench_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -lineinfo>)

  set(KBENCH_GPU_LIB kbench_cuda)

  # Standalone GPU-only sweep (the one you run under Nsight Compute).
  add_executable(gpu_microbench gpu/bench/gpu_microbench.cu)
  set_target_properties(gpu_microbench PROPERTIES CUDA_ARCHITECTURES "${KBENCH_CUDA_ARCHS}")
  target_link_libraries(gpu_microbench PRIVATE kbench_core kbench_cuda)
else()
  message(WARNING "No CUDA toolkit found — building host harness with GPU stub")
  add_library(kbench_cuda STATIC host/src/cuda_stub.cpp)
  set(KBENCH_GPU_LIB kbench_cuda)
endif()

# ---- Host harness -----------------------------------------------------------
add_executable(kbench host/src/main.cpp)
target_link_libraries(kbench PRIVATE kbench_core ${KBENCH_GPU_LIB})

# ---- Tests ------------------------------------------------------------------
enable_testing()
add_subdirectory(tests)
