@echo off
rem Run one validation check, or all of them.
rem
rem   check.cmd                       every native_engine\tools\check_*_cpp.py
rem   check.cmd check_correct_cpp.py  just that one
rem
rem The checks compare a C++ executable with `mocap/` in the reference tree, so
rem that tree goes on PYTHONPATH and the bundled interpreter is used when it is
rem there. `RGB_MOCAP_DATA` points the reference's model store at this tree, so it
rem reads the same models/ the application uses. The built executables are read
rem from native_engine\build_gpu\Release.
setlocal enabledelayedexpansion
set "HERE=%~dp0"
set "HERE=%HERE:~0,-1%"
set "PYTHONPATH=%HERE%\_legacy_python"
set "RGB_MOCAP_DATA=%HERE%"
rem The reference loads its native correction module from third_party, relative to
rem its own folder; link the shared copy instead of duplicating it.
if not exist "%HERE%\_legacy_python\third_party" (
    cmd /c mklink /J "%HERE%\_legacy_python\third_party" "%HERE%\third_party" >nul 2>&1
)
set "PYTHON=%HERE%\_legacy_python\runtime\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
rem The checks build projects, clip copies and preview frames in scratch space, and
rem the server writes its child logs there too. The system temp directory is
rem usually the small system drive, so point all of it at this tree instead; the
rem folder is disposable and its leftovers can be deleted at any time. Some of
rem them are junctions to models\ and data\, so delete the folder with explorer
rem or `rd` rather than a tool that follows links.
if not exist "%HERE%\.tmp" mkdir "%HERE%\.tmp"
set "TEMP=%HERE%\.tmp"
set "TMP=%HERE%\.tmp"
set "TMPDIR=%HERE%\.tmp"
rem The parity checks read one recorded project. It is copied in once so the
rem stage outputs land in this tree instead of in the reference tree.
if not exist "%HERE%\projects" mkdir "%HERE%\projects"
if not exist "%HERE%\projects\_native_sam_test" (
    xcopy "%HERE%\_legacy_python\projects\_native_sam_test" "%HERE%\projects\_native_sam_test" /E /I /Q >nul
)
rem The reference detector and ReID clients look for the old gpu_run layout;
rem point them at the build and the graphs this tree actually has.
rem The reference also asks cuda_probe whether a GPU exists; without it the
rem services silently run on the CPU provider.
set "RGB_MOCAP_CUDA_PROBE=%HERE%\native_engine\build_gpu\Release\cuda_probe.exe"
set "RGB_MOCAP_NATIVE_DETECTOR_EXE=%HERE%\native_engine\build_gpu\Release\detector_service.exe"
set "RGB_MOCAP_NATIVE_DETECTOR_MODEL=%HERE%\models\graphs\yolov8x.onnx"
set "RGB_MOCAP_NATIVE_REID_EXE=%HERE%\native_engine\build_gpu\Release\reid_service.exe"
set "RGB_MOCAP_NATIVE_REID_MODEL=%HERE%\models\graphs\osnet_x0_25.onnx"
set "RGB_MOCAP_NATIVE_DIT_EXE=%HERE%\native_engine\build_gpu\Release\flow_dit_service.exe"
set "RGB_MOCAP_NATIVE_DIT_MODEL=%HERE%\models\graphs\flow\denoise_step.onnx"
set "RGB_MOCAP_NATIVE_DIT_STATS=%HERE%\data\flow\decode_stats.npz"
set "RGB_MOCAP_NATIVE_SAM_EXE=%HERE%\native_engine\build_gpu\Release\sam_service.exe"
set "RGB_MOCAP_NATIVE_SAM_MODELS=%HERE%\models\graphs\sam"
set "RGB_MOCAP_NATIVE_SAM_CONSTANTS=%HERE%\data\sam\constants.bin"
set "RGB_MOCAP_NATIVE_VGGT_EXE=%HERE%\native_engine\build_gpu\Release\vggt_service.exe"
set "RGB_MOCAP_NATIVE_VGGT_MODEL=%HERE%\models\graphs\flow\vggt_pose_enc_mha.onnx"

if not "%~1"=="" (
    "%PYTHON%" "%HERE%\native_engine\tools\%~1" %2 %3 %4 %5 %6
    rem Delayed expansion: %errorlevel% is read when a block is parsed, so this
    rem returned the code of whatever ran before the check.
    exit /b !errorlevel!
)

set "FAILED="
set "RAN=0"
rem The C++ port's own checks.
for %%F in ("%HERE%\native_engine\tools\check_*_cpp.py") do (
    set /a RAN+=1
    echo === %%~nxF
    "%PYTHON%" "%%F"
    if errorlevel 1 set "FAILED=!FAILED! %%~nxF"
)
rem The checks that drive Blender to read back what the export wrote. They skip when no
rem Blender is configured, so a machine without one still runs the suite; where one is
rem present this is the only place the driver-point importer is exercised.
for %%F in ("%HERE%\native_engine\tools\check_*_import.py") do (
    set /a RAN+=1
    echo === %%~nxF
    "%PYTHON%" "%%F"
    if errorlevel 1 set "FAILED=!FAILED! %%~nxF"
)
echo.
if defined FAILED (
    echo FAILED:!FAILED!
    exit /b 1
)
echo ALL !RAN! CHECKS OK
exit /b 0
