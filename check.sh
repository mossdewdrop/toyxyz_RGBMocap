#!/bin/sh
# Run the checks on Linux.
#
#   ./check.sh                        every check_*_cpp.py and check_*_import.py
#   ./check.sh check_bvh_cpp.py       one check
#
# The overrides below mirror `check.cmd`'s: the reference modules resolve the native services and
# their graphs from the environment first, and their own candidate lists are Windows-shaped (they
# look under `native_engine/gpu_run/` and `native_engine/build/`), so on this side the paths are
# spelled out here instead. `PYTHON` must be an interpreter with numpy — a plain `python3` often is
# not, so it is taken from the environment when set.
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python3}
BUILD="$HERE/native_engine/build_gpu"
ENGINE="$BUILD/Release"
[ -d "$ENGINE" ] || ENGINE="$BUILD"
MODELS="$HERE/models"
DATA="$HERE/data"

export PYTHONPATH="$HERE/_legacy_python"
export RGB_MOCAP_DATA="$HERE"
mkdir -p "$HERE/.tmp"
export TMPDIR="$HERE/.tmp" TEMP="$HERE/.tmp" TMP="$HERE/.tmp"

# The asset fixtures (Anna, the MMD models, the facecap head, the close-up clip)
# live beside the tree rather than inside it; the checks take the location from
# here instead of a Windows absolute path.
export RGB_MOCAP_EXAMPLE_DATA="$HERE/../example_data"
export MOCAP_MMD_FIXTURE="$HERE/../example_data/mmd"
# The checks that drive Blender skip without one; the deployment's .env names it.
if [ -z "${RGB_MOCAP_BLENDER:-}" ] && [ -f "$HERE/dist/.env" ]; then
    BLENDER=$(sed -n 's/^RGB_MOCAP_BLENDER=//p' "$HERE/dist/.env" | head -1)
    if [ -n "$BLENDER" ] && [ -x "$BLENDER" ]; then
        export RGB_MOCAP_BLENDER="$BLENDER"
    fi
fi

export RGB_MOCAP_CUDA_PROBE="$ENGINE/cuda_probe"
export RGB_MOCAP_NATIVE_DETECTOR_EXE="$ENGINE/detector_service"
export RGB_MOCAP_NATIVE_DETECTOR_MODEL="$MODELS/graphs/yolov8x.onnx"
export RGB_MOCAP_NATIVE_REID_EXE="$ENGINE/reid_service"
export RGB_MOCAP_NATIVE_REID_MODEL="$MODELS/graphs/osnet_x0_25.onnx"
export RGB_MOCAP_NATIVE_DIT_EXE="$ENGINE/flow_dit_service"
export RGB_MOCAP_NATIVE_DIT_MODEL="$MODELS/graphs/flow/denoise_step.onnx"
export RGB_MOCAP_NATIVE_DIT_STATS="$DATA/flow/decode_stats.npz"
export RGB_MOCAP_NATIVE_SAM_EXE="$ENGINE/sam_service"
export RGB_MOCAP_NATIVE_SAM_MODELS="$MODELS/graphs/sam"
export RGB_MOCAP_NATIVE_SAM_CONSTANTS="$DATA/sam/constants.bin"
export RGB_MOCAP_NATIVE_VGGT_EXE="$ENGINE/vggt_service"
export RGB_MOCAP_NATIVE_VGGT_MODEL="$MODELS/graphs/flow/vggt_pose_enc_mha.onnx"
export RGB_MOCAP_NATIVE_HAMER_EXE="$ENGINE/hamer_service"
export RGB_MOCAP_NATIVE_HAMER_MODEL="$MODELS/graphs/hamer/hand_pose.onnx"

# The page checks drive a Chromium-family browser and say "no browser installed" without one, which
# reads like a pass. A Linux host usually has none in the places they look, so a Chrome-for-Testing
# download beside the tree is picked up here; `RGB_MOCAP_BROWSER` in the environment still wins.
if [ -z "${RGB_MOCAP_BROWSER:-}" ]; then
    for candidate in "$HERE/../tools/chrome-headless-shell-linux64/chrome-headless-shell" \
                     "$HERE/tools/chrome-headless-shell-linux64/chrome-headless-shell"; do
        if [ -x "$candidate" ]; then
            export RGB_MOCAP_BROWSER="$candidate"
            break
        fi
    done
fi

if [ $# -gt 0 ]; then
    ONE=$1
    shift
    exec "$PYTHON" "$HERE/native_engine/tools/$ONE" "$@"
fi

FAILED=""
RAN=0
for file in "$HERE"/native_engine/tools/check_*_cpp.py \
            "$HERE"/native_engine/tools/check_*_import.py; do
    [ -f "$file" ] || continue
    RAN=$((RAN + 1))
    echo "=== $(basename "$file")"
    if ! "$PYTHON" "$file"; then
        FAILED="$FAILED $(basename "$file")"
    fi
done

echo
if [ -n "$FAILED" ]; then
    echo "FAILED:$FAILED"
    exit 1
fi
echo "ALL $RAN CHECKS OK"
