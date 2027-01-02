#
# ⚡ TinyCoder AI
#
# Copyright (c) 2026-2027 Mikhail Gorshkov (mikhail.gorshkov@gmail.com)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

cmake_minimum_required(VERSION 3.18.0)

# TinyCoder OpenAI Provider — native bridge build
# ---------------------------------------------------------------------------
# Builds the C ABI shim (native/tinycoder_shim.cpp) into a shared library
# (libtinycoder_bridge.so) linked against the tinycoder-inference engine. The
# Go binary is then built with:
#
#   CGO_ENABLED=1 go build -tags tinycoder_native \
#       -o build/bin/tinycoder-openai ./cmd/tinycoder-openai
#
# Use scripts/build.sh to automate both steps.
#
# The inference engine is fetched from git via FetchContent (like np/cmake in
# the engine itself). Use -DTINYCODER_INFERENCE_TAG=<tag-or-commit> to pin a
# revision, or -DTINYCODER_INFERENCE_SOURCE_DIR=<path> for an offline/local
# checkout.
# ---------------------------------------------------------------------------
project(tinycoder_openai VERSION 0.5.0 DESCRIPTION "OpenAI- and Anthropic-compatible HTTP gateway for TinyCoder inference" LANGUAGES CXX)

include(FetchContent)

# ---- Options ----
# CUDA GPU offload is ON by default; pass -DENABLE_CUDA=OFF for a CPU build.
option(ENABLE_CUDA "Build the inference core with CUDA GPU offload" ON)
option(TINYCODER_BUILD_TESTS "Build tinycoder-inference unit tests/benchmarks" OFF)
# Portability defaults for the inference core. AVX-512/AMX are opt-in because a
# binary whose BASE engine code emits those instructions will SIGILL on hosts
# without them (the runtime dispatch only covers the per-file kernel TUs).
# Explicit -DENABLE_AVX512=ON / -DENABLE_AMX=ON still take precedence.
set(ENABLE_AVX2 "Enable AVX2 in the inference core" CACHE BOOL "ON")
set(ENABLE_AVX512 "Enable AVX-512 in the inference core (AVX-512 hosts only)" CACHE BOOL "OFF")
set(ENABLE_AVX512_VBMI "Enable AVX-512 VBMI in the inference core (Ice Lake+ only)" CACHE BOOL "OFF")
set(ENABLE_AVX512_VBMI2 "Enable AVX-512 VBMI2 in the inference core (Ice Lake+ only)" CACHE BOOL "OFF")
set(ENABLE_AMX "Enable AMX in the inference core (Sapphire Rapids+ only)" CACHE BOOL "OFF")

# ---- Inference engine sources ----
# The engine is fetched from git at the pinned revision (FetchContent) by
# default; TINYCODER_INFERENCE_SOURCE_DIR supplies a local checkout for offline
# or development builds.
set(TINYCODER_INFERENCE_REPOSITORY "https://github.com/mgorshkov/tinycoder-inference.git"
    CACHE STRING "Git repository for tinycoder-inference")
set(TINYCODER_INFERENCE_TAG "f78a90779b15ef99abc0b78c3b3b9545b048fb1a"
    CACHE STRING "Git tag/branch/commit for tinycoder-inference")
set(TINYCODER_INFERENCE_SOURCE_DIR ""
    CACHE PATH "Local tinycoder-inference checkout (bypasses FetchContent)")
set(TINYCODER_CMAKE_SOURCE_DIR ""
    CACHE PATH "Local mgorshkov/cmake checkout (offline builds)")

# Forward the engine build options BEFORE MakeAvailable: the engine's own
# FetchContent logic fetches its np/cmake dependencies unless a parent has
# already provided them.
set(BUILD_TESTS ${TINYCODER_BUILD_TESTS} CACHE BOOL "" FORCE)
set(ENABLE_CUDA ${ENABLE_CUDA} CACHE BOOL "" FORCE)
set(ENABLE_AVX2 ${ENABLE_AVX2} CACHE BOOL "" FORCE)
set(ENABLE_AVX512 ${ENABLE_AVX512} CACHE BOOL "" FORCE)
set(ENABLE_AVX512_VBMI ${ENABLE_AVX512_VBMI} CACHE BOOL "" FORCE)
set(ENABLE_AVX512_VBMI2 ${ENABLE_AVX512_VBMI2} CACHE BOOL "" FORCE)
set(ENABLE_AMX ${ENABLE_AMX} CACHE BOOL "" FORCE)

# ---- CUDA device-link setup ----
# tinycoder_core is built with CUDA separable compilation, so its .cu TUs
# reference device-link registration thunks (__cudaRegisterLinkedBinary_*).
# Those are produced by nvcc, but only RESOLVED by nvcc's device-link (-dlink)
# pass, which CMake runs for a target only when the CUDA language is enabled and
# the target opts in (CUDA_SEPARABLE_COMPILATION). The engine's own executables
# get that pass automatically because the engine enables CUDA in its
# Globals.cmake, but tinycoder_bridge is a plain CXX shared library created in
# THIS project — without CUDA enabled here CMake emits no device-link step and
# the .so fails to link with:
#   undefined reference to `__cudaRegisterLinkedBinary_...'
# So enable the CUDA language up front (before the engine is added) and pin the
# architecture list.
#
# The engine hardcodes CMAKE_CUDA_ARCHITECTURES to 75 80 86 in Globals.cmake
# (RTX 20xx/30xx/40xx) with a plain set(), which shadows any parent cache value,
# so the bridge must device-link for the SAME set of architectures or nvlink
# rejects the differing fatbins. Mirror that list here.
if(ENABLE_CUDA)
    # Semicolon-separated list (CMake list); must match the engine's list.
    set(TINYCODER_CUDA_ARCHITECTURES "75;80;86" CACHE STRING
        "CUDA architectures for the bridge device link (must match the engine)")
    set(CMAKE_CUDA_ARCHITECTURES "${TINYCODER_CUDA_ARCHITECTURES}" CACHE STRING
        "CUDA architectures" FORCE)
    enable_language(CUDA)
endif()

# A local cmake checkout avoids the engine's own network fetch for offline builds.
if(TINYCODER_CMAKE_SOURCE_DIR)
    if(NOT EXISTS "${TINYCODER_CMAKE_SOURCE_DIR}/Config.cmake")
        message(FATAL_ERROR "TINYCODER_CMAKE_SOURCE_DIR does not contain Config.cmake: ${TINYCODER_CMAKE_SOURCE_DIR}")
    endif()
    set(cmake_SOURCE_DIR "${TINYCODER_CMAKE_SOURCE_DIR}")
endif()

if(TINYCODER_INFERENCE_SOURCE_DIR)
    if(NOT EXISTS "${TINYCODER_INFERENCE_SOURCE_DIR}/CMakeLists.txt")
        message(FATAL_ERROR "TINYCODER_INFERENCE_SOURCE_DIR does not contain CMakeLists.txt: ${TINYCODER_INFERENCE_SOURCE_DIR}")
    endif()
    message(STATUS "tinycoder-openai: using local tinycoder-inference at ${TINYCODER_INFERENCE_SOURCE_DIR}")
    set(TINYCODER_INFERENCE_DIR "${TINYCODER_INFERENCE_SOURCE_DIR}")
    add_subdirectory("${TINYCODER_INFERENCE_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/tinycoder_inference_local")
else()
    # Always clone the engine from git at the requested revision. Full commit
    # hashes must be fetched without shallow restrictions so the requested
    # revision resolves reliably.
    message(STATUS "tinycoder-openai: fetching tinycoder-inference from ${TINYCODER_INFERENCE_REPOSITORY}@${TINYCODER_INFERENCE_TAG}")
    set(_tc_inference_shallow TRUE)
    # CMake's regex engine does not implement the {40} repetition, so the old
    # single-regex test never matched and GIT_SHALLOW stayed on for full commit
    # hashes.  Check the length and the character class separately instead.
    string(LENGTH "${TINYCODER_INFERENCE_TAG}" _tc_inference_tag_len)
    if(_tc_inference_tag_len EQUAL 40 AND TINYCODER_INFERENCE_TAG MATCHES "^[0-9a-fA-F]+$")
        set(_tc_inference_shallow FALSE)
    endif()
    FetchContent_Declare(
        tinycoder_inference
        GIT_REPOSITORY "${TINYCODER_INFERENCE_REPOSITORY}"
        GIT_TAG "${TINYCODER_INFERENCE_TAG}"
        GIT_SHALLOW ${_tc_inference_shallow}
    )
    # MakeAvailable clones the engine (git fetch) AND add_subdirectory's it, so
    # we must not call add_subdirectory ourselves.
    FetchContent_MakeAvailable(tinycoder_inference)
    set(TINYCODER_INFERENCE_DIR "${tinycoder_inference_SOURCE_DIR}")
endif()

# ---- C ABI bridge shim ----
# Built as a SHARED library so its transitive static dependencies
# (tinycoder_core, np, OpenMP) are all resolved inside it. This makes the cgo
# link line trivial (-ltinycoder_bridge) and avoids static-archive ordering
# problems. The Go cgo directive sets an rpath back to this directory.
add_library(tinycoder_bridge SHARED
    native/tinycoder_shim.cpp
)
set_target_properties(tinycoder_bridge PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    # internal/engine/native -> ../../../build/native
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
target_include_directories(tinycoder_bridge PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/native"
    "${TINYCODER_INFERENCE_DIR}/include"
)
target_compile_features(tinycoder_bridge PRIVATE cxx_std_20)
target_link_libraries(tinycoder_bridge PRIVATE tinycoder_core)

# The engine's shared cmake module (np/cmake Globals.cmake) enables OpenMP by
# appending OpenMP_CXX_FLAGS to CMAKE_CXX_FLAGS and OpenMP_EXE_LINKER_FLAGS to
# CMAKE_EXE_LINKER_FLAGS only. Executables therefore link libgomp, but a SHARED
# library target does not: the linker happily leaves omp_*/GOMP_* symbols
# undefined in libtinycoder_bridge.so, and the cgo link of the Go binary then
# fails with "undefined reference to omp_get_thread_num/GOMP_parallel".
# Link the OpenMP runtime into the .so explicitly so it records its own
# dependency (DT_NEEDED libgomp) and the cgo link stays a plain
# -ltinycoder_bridge.
if(ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(tinycoder_bridge PRIVATE OpenMP::OpenMP_CXX)
    else()
        message(WARNING "tinycoder-openai: ENABLE_OPENMP is ON but OpenMP was not found; the bridge may contain unresolved omp_* symbols")
    endif()
endif()

# When CUDA is enabled, make CMake run the device-link step on the bridge so the
# __cudaRegisterLinkedBinary_* thunks pulled from the tinycoder_core static
# library are resolved. cudadevrt provides the device-side runtime those linked
# binaries call into (__nv_cuda_device* helpers) and must be linked explicitly.
if(ENABLE_CUDA)
    set_target_properties(tinycoder_bridge PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
    find_library(CUDADEVRT_LIBRARY cudadevrt)
    if(CUDADEVRT_LIBRARY)
        target_link_libraries(tinycoder_bridge PRIVATE "${CUDADEVRT_LIBRARY}")
    else()
        message(WARNING "tinycoder-openai: libcudadevrt not found; the CUDA device link may fail")
    endif()
endif()

message(STATUS "tinycoder-openai: bridge -> ${CMAKE_BINARY_DIR}/libtinycoder_bridge.so")
message(STATUS "tinycoder-openai: CUDA=${ENABLE_CUDA}")
if(ENABLE_CUDA)
    message(STATUS "tinycoder-openai: CUDA architectures = ${CMAKE_CUDA_ARCHITECTURES}")
endif()
