cmake_minimum_required(VERSION 3.22)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
        set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures")
    else()
        execute_process(
            COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
            OUTPUT_VARIABLE CUDA_COMPUTE_CAPABILITY
            OUTPUT_STRIP_TRAILING_WHITESPACE
            COMMAND_ERROR_IS_FATAL ANY
        )
        string(REGEX MATCH "^[0-9]+\\.[0-9]+" CUDA_COMPUTE_CAPABILITY "${CUDA_COMPUTE_CAPABILITY}")
        string(REPLACE "." "" CUDA_COMPUTE_CAPABILITY "${CUDA_COMPUTE_CAPABILITY}")
        set(CMAKE_CUDA_ARCHITECTURES "${CUDA_COMPUTE_CAPABILITY}" CACHE STRING "CUDA architectures")
    endif()
endif()

project(ed25519_gpu_vanity VERSION 1.0.0 LANGUAGES CXX CUDA)

set(VANITY_VERSION "${PROJECT_VERSION}" CACHE STRING "Application version")
if(NOT VANITY_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+([.-][0-9A-Za-z.-]+)?$")
    message(FATAL_ERROR "VANITY_VERSION must be a valid SemVer-like version, got: ${VANITY_VERSION}")
endif()

if(WIN32)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# C++17 keeps host and CUDA toolchains aligned across Ubuntu 22.04+ and Windows MSVC.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(VANITY_ATTEMPTS_PER_EXECUTION 10000 CACHE STRING "Candidates processed by each thread per kernel launch")
set(VANITY_MAX_REGISTER_COUNT 128 CACHE STRING "CUDA register limit (auto, 64, 80, 96, 112, or 128)")
set(VANITY_THREADS_PER_BLOCK 512 CACHE STRING "CUDA threads per block (128, 256, or 512)")

set(VANITY_REGISTER_CHOICES auto 64 80 96 112 128)
if(NOT VANITY_MAX_REGISTER_COUNT IN_LIST VANITY_REGISTER_CHOICES)
    message(FATAL_ERROR "VANITY_MAX_REGISTER_COUNT must be one of: ${VANITY_REGISTER_CHOICES}")
endif()

set(VANITY_BLOCK_SIZE_CHOICES 128 256 512)
if(NOT VANITY_THREADS_PER_BLOCK IN_LIST VANITY_BLOCK_SIZE_CHOICES)
    message(FATAL_ERROR "VANITY_THREADS_PER_BLOCK must be one of: ${VANITY_BLOCK_SIZE_CHOICES}")
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/release")

add_library(vanity-engine STATIC
    src/search/result_writer.cpp
    src/search/vanity_kernel.cu
    src/search/vanity_search.cu
)
target_compile_options(vanity-engine PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>
    $<$<COMPILE_LANGUAGE:CUDA>:--threads=0>
)
if(NOT VANITY_MAX_REGISTER_COUNT STREQUAL "auto")
    target_compile_options(vanity-engine PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--maxrregcount=${VANITY_MAX_REGISTER_COUNT}>
    )
    set(VANITY_USE_LAUNCH_BOUNDS 0)
else()
    set(VANITY_USE_LAUNCH_BOUNDS 1)
endif()
target_include_directories(vanity-engine PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_compile_definitions(vanity-engine PRIVATE
    VANITY_ATTEMPTS_PER_EXECUTION=${VANITY_ATTEMPTS_PER_EXECUTION}
    VANITY_THREADS_PER_BLOCK=${VANITY_THREADS_PER_BLOCK}
    VANITY_REGISTER_LIMIT="${VANITY_MAX_REGISTER_COUNT}"
    VANITY_USE_LAUNCH_BOUNDS=${VANITY_USE_LAUNCH_BOUNDS}
)
set_property(TARGET vanity-engine PROPERTY NO_SYSTEM_FROM_IMPORTED TRUE)

add_executable(solana-vanity-cuda src/main.cpp)
target_compile_definitions(solana-vanity-cuda PRIVATE
    VANITY_VERSION="${VANITY_VERSION}"
)
target_link_libraries(solana-vanity-cuda PRIVATE vanity-engine)

include(CTest)
if(BUILD_TESTING)
    add_test(NAME solana_vanity_cuda_help
        COMMAND solana-vanity-cuda --help)
    add_test(NAME solana_vanity_cuda_version
        COMMAND solana-vanity-cuda --version)
endif()
