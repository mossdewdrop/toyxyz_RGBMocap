#!/bin/sh
# Configure, build and lay out the native application.
#
#   ./build.sh [ORT_DIR] [options]
#
# ORT_DIR points at an ONNX Runtime package (include/, lib/, bin/). It is taken
# from the first argument, then from the ORT_DIR environment variable, then from
# sdk/onnxruntime beside this script, so a machine with any one of them needs no
# flag at all. Everything lands in dist/:
#
#   bin/     the front end and the shared libraries it loads
#   engine/  the inference services and the pipeline stages
#   models/  where the exported ONNX graphs and body models live
#   web/     the static front end
#
# options:
#   --prefix DIR     install here instead of <tree>/dist
#   --build-dir DIR  configure here instead of <tree>/native_engine/build_gpu
#   --config NAME    Release (default) or Debug
#   --target NAME    build one target instead of all of them
#   --generator G    pass -G to cmake (e.g. Ninja; default is the platform one)
#   --clean          delete the build directory first
#   --no-install     build only, skip cmake --install
#   --help           this text
#
# The ONNX Runtime package must be the CUDA build for GPU inference; the CPU
# build configures and links but every service falls back to the CPU provider.
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)

PREFIX="$HERE/dist"
BUILD_DIR="$HERE/native_engine/build_gpu"
CONFIG=Release
TARGET=
GENERATOR=
CLEAN=0
INSTALL=1
ORT_ARG=

usage() {
    cat <<'TEXT'
usage: build.sh [ORT_DIR] [options]

  --prefix DIR     install here instead of <tree>/dist
  --build-dir DIR  configure here instead of <tree>/native_engine/build_gpu
  --config NAME    Release (default) or Debug
  --target NAME    build one target instead of all of them
  --generator G    pass -G to cmake (e.g. Ninja; default is the platform one)
  --clean          delete the build directory first
  --no-install     build only, skip cmake --install
  --help           this text

Prerequisites: cmake 3.20+, a C++17 compiler, pkg-config and the
libavcodec/libavformat/libavutil/libswscale development packages.
TEXT
}

while [ $# -gt 0 ]; do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --prefix) PREFIX=$2; shift 2 ;;
        --build-dir) BUILD_DIR=$2; shift 2 ;;
        --config) CONFIG=$2; shift 2 ;;
        --target) TARGET=$2; shift 2 ;;
        --generator) GENERATOR=$2; shift 2 ;;
        --clean) CLEAN=1; shift ;;
        --no-install) INSTALL=0; shift ;;
        --*) echo "unknown option: $1" >&2; echo "usage: build.sh [ORT_DIR] [options]  (--help for the list)" >&2; exit 2 ;;
        *) ORT_ARG=$1; shift ;;
    esac
done

if [ -z "$ORT_ARG" ] && [ -n "${ORT_DIR:-}" ]; then
    ORT_ARG=$ORT_DIR
fi
if [ -z "$ORT_ARG" ] && [ -f "$HERE/sdk/onnxruntime/include/onnxruntime_cxx_api.h" ]; then
    ORT_ARG="$HERE/sdk/onnxruntime"
fi

if ! command -v cmake >/dev/null 2>&1; then
    echo "cmake was not found on PATH" >&2
    exit 1
fi

if [ -n "$ORT_ARG" ] && [ ! -f "$ORT_ARG/include/onnxruntime_cxx_api.h" ]; then
    echo "not an ONNX Runtime package: $ORT_ARG/include/onnxruntime_cxx_api.h is missing" >&2
    echo "pass the package root as the first argument, or set ORT_DIR" >&2
    exit 1
fi

if [ "$CLEAN" = 1 ]; then
    echo "removing $BUILD_DIR"
    rm -rf "$BUILD_DIR"
fi

if [ -n "$GENERATOR" ] && [ -n "$ORT_ARG" ]; then
    cmake -S "$HERE/native_engine" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE="$CONFIG" \
          -G "$GENERATOR" -DORT_DIR="$ORT_ARG"
elif [ -n "$GENERATOR" ]; then
    cmake -S "$HERE/native_engine" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE="$CONFIG" -G "$GENERATOR"
elif [ -n "$ORT_ARG" ]; then
    cmake -S "$HERE/native_engine" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE="$CONFIG" -DORT_DIR="$ORT_ARG"
else
    cmake -S "$HERE/native_engine" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE="$CONFIG"
fi

JOBS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
if [ -n "$TARGET" ]; then
    cmake --build "$BUILD_DIR" --config "$CONFIG" --parallel "$JOBS" --target "$TARGET"
else
    cmake --build "$BUILD_DIR" --config "$CONFIG" --parallel "$JOBS"
fi

# The checks name Windows executables (`bvh_probe.exe`) and look for them under a `Release/`
# directory, because that is what the multi-config generator produces on Windows. A single-config
# generator on Linux writes the binaries flat into the build directory, so the two expectations are
# met with a shim: every executable gets a `.exe` alias and `Release` points at its own directory.
# Without it, every check on a Linux machine reports "not built" and skips, which reads like a pass.
if [ "$(uname -s)" != "MINGW"* ] && [ "$(uname -s)" != "MSYS"* ] && [ -d "$BUILD_DIR" ]; then
    (cd "$BUILD_DIR" && [ -e Release ] || ln -s . Release)
    (cd "$BUILD_DIR" && for f in *; do
        # A name that already ends in `.exe` is a previous run's alias: aliasing it would leave
        # `tool.exe.exe` behind, and the next run another. Shared libraries are not the checks'
        # targets either, and `libfoo.so.exe` only adds noise.
        case "$f" in *.exe|*.so|*.so.*|*.dll) continue ;; esac
        if [ -f "$f" ] && [ -x "$f" ] && [ ! -e "$f.exe" ]; then ln -sf "$f" "$f.exe"; fi
    done)
fi

if [ "$INSTALL" = 1 ]; then
    cmake --install "$BUILD_DIR" --config "$CONFIG" --prefix "$PREFIX"
    echo
    echo "installed to $PREFIX"
    echo "start it with: $PREFIX/RGBMoCap.sh"
fi
