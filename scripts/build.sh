#!/usr/bin/env bash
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

#
# build.sh — build the tinycoder-openai provider.
#
#   ./scripts/build.sh                 # native CUDA build (default)
#   ./scripts/build.sh --cpu           # native build, CPU only
#   ./scripts/build.sh --stub          # stub engine (no native deps; dev/tests)
#   ./scripts/build.sh --debug         # Debug build
#   ./scripts/build.sh --no-clean      # reuse the native build tree (incremental)
#
# The native build fetches tinycoder-inference from git via CMake FetchContent
# (like the engine fetches its own np/cmake dependencies), and produces
# build/native/libtinycoder_bridge.so, then compiles the Go binary with CGO
# (the native engine is the default; no build tag is needed). Pin a revision
# with `-DTINYCODER_INFERENCE_TAG=<tag-or-commit>` passed via CMAKE_ARGS, or
# use a local checkout with -DTINYCODER_INFERENCE_SOURCE_DIR=<path>, e.g.
#   CMAKE_ARGS="-DTINYCODER_INFERENCE_TAG=v1.2" ./scripts/build.sh
#
# The native build tree (build/native) is removed before configuring for a
# from-scratch build (default). Pass --no-clean / --incremental or set
# TINYCODER_CLEAN=0 to reuse it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"

MODE="native"
CUDA="ON"
BUILD_TYPE="Release"
# Clean by default: a reused tree keeps a stale CMakeCache.txt. --no-clean /
# --incremental / TINYCODER_CLEAN=0 opt out.
CLEAN="${TINYCODER_CLEAN:-1}"
# Native CMake build tree (only this is removed by a clean build).
BUILD_DIR="build/native"
# Extra CMake arguments, e.g. CMAKE_ARGS="-DTINYCODER_INFERENCE_TAG=v1.2".
read -r -a EXTRA_CMAKE_ARGS <<<"${CMAKE_ARGS:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --native) MODE="native" ;;
        --stub)   MODE="stub" ;;
        --cuda)   CUDA="ON" ;;
        --cpu)    CUDA="OFF" ;;
        --debug)  BUILD_TYPE="Debug" ;;
        --clean)      CLEAN="1" ;;
        --no-clean|--incremental) CLEAN="0" ;;
        -h|--help)
            sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

# Delete the native build tree, but only something that is recognisably a
# build tree: a CMake cache, or a directory under this repo's build/. A typo
# in the path must never turn into an rm -rf of source.
clean_build_dir() {
    [[ -e "${BUILD_DIR}" ]] || return 0
    local abs
    abs="$(readlink -f -- "${BUILD_DIR}" 2>/dev/null || true)"
    if [[ -z "${abs}" || "${abs}" == "/" || "${abs}" == "${HOME}" || \
          "${abs}" == "${ROOT}" ]]; then
        echo "ERROR: refusing to delete '${BUILD_DIR}'" >&2
        exit 1
    fi
    if [[ -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
        : # a CMake build tree
    elif [[ "${abs}" == "${ROOT}/build/"* ]]; then
        : # a build/ subdirectory (e.g. after a failed configure)
    else
        echo "ERROR: refusing to delete '${BUILD_DIR}': it is not a CMake" >&2
        echo "       build tree. Delete it manually if that is intended." >&2
        exit 1
    fi
    echo "Removing '${BUILD_DIR}' for a from-scratch build"
    rm -rf -- "${BUILD_DIR:?}"
}

mkdir -p build/bin

if [[ "$MODE" == "native" ]]; then
    if [[ "${CLEAN}" == "1" ]]; then
        clean_build_dir
    fi
    echo "==> Configuring native bridge (CUDA=$CUDA, type=$BUILD_TYPE, clean=$([[ "${CLEAN}" == "1" ]] && echo yes || echo no))"
    # AVX-512 (incl. VBMI/VBMI2)/AMX stay OFF by default (portable AVX2 build);
    # a base engine compiled with those ISA extensions SIGILLs on hosts that
    # lack them. Enable explicitly with -DENABLE_AVX512=ON (and
    # -DENABLE_AVX512_VBMI=ON / -DENABLE_AVX512_VBMI2=ON) only on known-capable
    # hosts. CUDA is ON by default (pass --cpu to disable).
    cmake -B "$BUILD_DIR" -S . \
        -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
        -DENABLE_CUDA="$CUDA" \
        -DENABLE_AVX2=ON \
        -DENABLE_AVX512=OFF \
        -DENABLE_AVX512_VBMI=OFF \
        -DENABLE_AVX512_VBMI2=OFF \
        -DENABLE_AMX=OFF \
        "${EXTRA_CMAKE_ARGS[@]}"
    echo "==> Building tinycoder_bridge"
    cmake --build "$BUILD_DIR" --config "$BUILD_TYPE" -j"$(nproc)"
    echo "==> Building Go binary (native engine)"
    CGO_ENABLED=1 go build \
        -o build/bin/tinycoder-openai ./cmd/tinycoder-openai
else
    echo "==> Building Go binary (stub engine)"
    CGO_ENABLED=0 go build -tags tinycoder_stub \
        -o build/bin/tinycoder-openai ./cmd/tinycoder-openai
fi

echo "==> Done: build/bin/tinycoder-openai"
