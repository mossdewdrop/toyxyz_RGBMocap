# Building the native application

One source tree builds the whole application for Windows and Linux: the browser
front end (`mocap_server`), the ONNX Runtime inference services and every
pipeline stage. There is no runtime Python.

- [What you need](#what-you-need)
- [ONNX Runtime](#onnx-runtime)
- [Build](#build)
- [Install layout](#install-layout)
- [Verifying a build](#verifying-a-build)
- [Rebuilding one target](#rebuilding-one-target)
- [Troubleshooting](#troubleshooting)
- [Clean rebuild](#clean-rebuild)

## What you need

| | |
|---|---|
| CMake | 3.20 or newer |
| Compiler | Visual Studio 2022 with the C++ desktop workload (Windows), or GCC/Clang with C++17 |
| ONNX Runtime | a package **built with the CUDA execution provider**, matching the host's CUDA major version |
| CUDA / cuDNN | from your own installation — nothing CUDA-shaped is in this tree (see the [README](../README.md#requirements)) |
| GPU | an NVIDIA card with a current driver; `cuda_probe` reads facts through NVML |
| Third-party sources | `third_party/eigen`, `third_party/KimodoMotionCorrection`, `third_party/FlowHMR`, `third_party/OSNet` (all in-tree; configure fails loudly if Kimodo is missing) |

Linux additionally needs:

- `pkg-config` and the development packages for `libavcodec`, `libavformat`,
  `libavutil` and `libswscale` (they replace the Media Foundation decoder and
  the MP4 encoder used on Windows)
- `ffmpeg` at run time (`MOCAP_FFMPEG` or on `PATH`) for the preview encode

Windows uses Media Foundation from the Windows SDK, which the C++ desktop
workload already installs.

## ONNX Runtime

Configure links against an ONNX Runtime package: a folder with `include/`,
`lib/` and `bin/` (Windows) or `include/` and `lib/` (Linux). The CUDA build is
required for GPU inference — a CPU-only package configures and links, every
service then silently runs on the CPU provider.

**The package is found in this order:**

1. the first positional argument, `build.cmd <ORT_DIR>` / `./build.sh <ORT_DIR>`
2. the `ORT_DIR` environment variable (`ONNXRUNTIME_DIR` is accepted too)
3. `sdk/onnxruntime/` beside the build script

So an unpacked `sdk/onnxruntime/` needs no flags at all, and a machine with
`ORT_DIR` exported needs none either. Configure fails with an explicit message
when the header is missing.

```
sdk/onnxruntime/
  include/onnxruntime_cxx_api.h
  lib/onnxruntime.lib | libonnxruntime.so*
  bin/onnxruntime.dll
  bin/onnxruntime_providers_cuda.dll       <- the GPU provider
  bin/onnxruntime_providers_tensorrt.dll   <- optional, enables the TRT paths
```

The shared library and every `onnxruntime_providers_*` library are copied next
to **both** `bin/` and `engine/`: each executable loads ONNX Runtime from its own
folder (on Linux the executables also carry an `$ORIGIN` run path). If a provider
library is missing from that folder, ONNX Runtime falls back without an error in
the main log — see [Troubleshooting](#troubleshooting).

## Build

### Windows

```cmd
build.cmd
build.cmd D:\onnxruntime-win-x64-gpu-1.20.1
build.cmd --target mocap_server --no-install
build.cmd --clean
```

### Linux

```sh
./build.sh
./build.sh /opt/onnxruntime-linux-x64-gpu
./build.sh --target mocap_server --no-install
./build.sh --clean
```

Both scripts take the same options:

| Option | Meaning |
|---|---|
| `--prefix DIR` | install here instead of `<tree>/dist` |
| `--build-dir DIR` | configure here instead of `<tree>/native_engine/build_gpu` |
| `--config NAME` | `Release` (default) or `Debug` |
| `--target NAME` | build one target instead of all of them |
| `--clean` | delete the build directory first |
| `--no-install` | build only, skip `cmake --install` |
| `--help` | usage |

`build.cmd` additionally accepts `--generator` and `--arch` (defaults: Visual
Studio 17 2022, x64); `build.sh` accepts `--generator` (for example `Ninja`).

Each script does exactly three CMake steps, which is also the whole Linux build
if you prefer to run them by hand:

```sh
cmake -S native_engine -B native_engine/build_gpu \
      -DCMAKE_BUILD_TYPE=Release -DORT_DIR=/opt/onnxruntime-linux-x64-gpu
cmake --build native_engine/build_gpu --parallel
cmake --install native_engine/build_gpu --prefix dist
```

A full build of every target takes several minutes; most of it is the motion
correction and retarget targets, which are heavier than the services.

## Install layout

```
dist/
  RGBMoCap.cmd | RGBMoCap.sh   the launcher
  .env                         deployment settings (written once, never overwritten)
  bin/       mocap_server, onnxruntime + provider libraries
  engine/    services (detector, reid, pose, sam, flow_dit, vggt, hamer),
             stages (people_stage, flowhmr_project, correct_flow, export_flow,
             export_mesh, make_take, hand_refine, place_motion, blend_bundle),
             probes, and blend_export_scene.py for the Blender pass
  models/    graphs/*.onnx, body_models/smplh/neutral/model.npz, yolo/, reid/
  data/      flow/decode_stats.npz, sam/constants.bin
  web/       the static front end
  log/       one file per start
```

Model files are **neither built nor shipped**: obtain each checkpoint under its
own terms and convert it yourself, see [model-conversion.md](model-conversion.md).
On Windows the install step links each `models/<name>` folder that already exists
beside the source tree, so a development tree produces a runnable `dist/`
without copying multi-gigabyte graphs; `-DMOCAP_LINK_MODELS=OFF` turns that off.

`.env` is written on first install and kept afterwards, because it belongs to
whoever runs the server. The shipped template with every key documented is
`packaging/.env.example`; the keys themselves are in
[configuration.md](configuration.md).

The build also accepts `-DMOCAP_INSTALL_DEV_TOOLS=OFF` to leave the probes out of
`engine/`.

## Verifying a build

1. **Configuration found ONNX Runtime.** Configure prints the package it used;
   a missing header is a hard error, not a warning.

2. **The GPU is visible.**

   ```sh
   dist/engine/cuda_probe          # name, driver, VRAM, compute capability
   ```

3. **The CUDA provider actually loads.** Every service writes its own log under
   `/tmp/rgbmocap_<name>_cpp.log` (Linux) or `%TEMP%\rgbmocap_<name>_cpp.log`
   (Windows). A line about falling back to the CPU provider means the provider
   library is not beside the executable.

4. **The server starts.**

   ```sh
   dist/RGBMoCap.cmd          # or dist/RGBMoCap.sh
   ```

   It prints the URL it serves (the port is 0 by default, so the OS picks one)
   and writes the same to `dist/log/`.

5. **The models match the engine.** With a reference tree available:

   ```sh
   python3 native_engine/export/convert.py verify --models dist/models
   ```

   This checks each installed graph's input names, output arity and whether the
   native rewrites (Atan removal, `If` removal, fp16 weights) are in place. See
   [model-conversion.md](model-conversion.md#verifying-the-install).

6. **The reference checks (Windows, development only).**

   ```cmd
   check.cmd                       REM every native_engine\tools\check_*_cpp.py
   check.cmd check_correct_cpp.py  REM just one
   ```

   The checks compare a C++ executable with `_legacy_python/mocap`, so they need
   that tree and the bundled interpreter. They are validation only — nothing in
   `dist/` runs Python.

   `check.cmd` points `TEMP`, `TMP` and `TMPDIR` at `<tree>\.tmp` before running
   them: the checks copy clips, build projects and let the server write its child
   logs, which does not belong on the system drive. The folder is scratch and can
   be deleted; some of its contents are junctions to `models\` and `data\`, so
   remove it with Explorer or `rd` rather than a tool that follows links.

## Rebuilding one target

`--target` passes straight through to CMake, and only that target relinks:

```sh
./build.sh --target sam_service --no-install
```

**Replace a binary only while nothing is using it.** On Windows a running
`mocap_server` holds `engine/*.exe` open and the link or copy fails with a
"being used by another process" error; on Linux the file is replaced but the
running process keeps the old image. Stop the server (and any leftover
service) first:

```sh
pkill -f 'mocap_serve[r]'      # the bracket keeps the pattern out of its own match
pkill -f 'sam_servic[e]'
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ONNX Runtime was not found: .../include/onnxruntime_cxx_api.h is missing` | Pass the package root, or export `ORT_DIR`, or unpack it as `sdk/onnxruntime`. |
| Services run but the job takes 3–4× longer, logs mention the CPU provider | `onnxruntime_providers_cuda` is not beside the executable, or on Linux the CUDA/cuDNN libraries are not on the loader path. Check `LD_LIBRARY_PATH` / `CUDA_PATH`. |
| `LoadLibrary failed with error 126` for `onnxruntime_providers_cuda.dll` | The provider is there but *its* dependencies are not: cuDNN ships its DLLs in a versioned subfolder (`CUDNN\v9.5\bin\12.x`) that a plain `PATH` does not cover. Copy `cudart64_*`, `cublas64_*`, `cublasLt64_*` and `cudnn*64_9.dll` into the executable's folder, or into `runtime_cuda/` at the application root — both are searched first. |
| TensorRT paths never engage | The provider library is missing, or `LD_LIBRARY_PATH` in `dist/.env` does not point at the TensorRT `libs` folder (see the performance notes). The fallback is silent. |
| `PkgConfig::AV` not found (Linux) | Install `libavcodec-dev libavformat-dev libavutil-dev libswscale-dev`, or set `PKG_CONFIG_PATH`. |
| `The Kimodo sources are missing` | `third_party/KimodoMotionCorrection` was not checked out. |
| Link fails with a busy file | A server or service is running from that folder. Stop it and rerun. |
| `No space left on device` during install | `dist/` needs roughly the size of `bin/` + `engine/`; the models are separate. The Linux build also writes several GB into the build directory. |
| Windows: `mklink` warnings during install | Junction creation needs no privilege, but an existing `models/<name>` is left alone by design. Delete it if it points at the wrong place. |

## Clean rebuild

```sh
./build.sh --clean        # or: build.cmd --clean
```

`--clean` removes only the build directory. `dist/` is left alone so that
`.env`, `models/` and `projects/` survive; delete `dist/` yourself if you want a
pristine installation.

## Notes on portability

There is one tree, not two. Everything that differs between the platforms is in
`native_engine/src/platform.cpp` (child processes, executable folder, library
path, device copies, pipe sizing), `video.cpp` (Media Foundation versus
libavcodec) and `mp4_writer.cpp` (Media Foundation versus an ffmpeg child). Both
platforms must keep compiling — a change that only builds on one of them is a
regression.
