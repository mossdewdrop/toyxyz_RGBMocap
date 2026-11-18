@echo off
rem Configure, build and lay out the native application.
rem
rem   build.cmd [ORT_DIR] [options]
rem
rem ORT_DIR points at an ONNX Runtime package (include/, lib/, bin/). It is taken
rem from the first argument, then from the ORT_DIR environment variable, then from
rem sdk\onnxruntime beside this script, so a machine with any one of them needs no
rem flag at all. Everything lands in dist\:
rem
rem   bin\     the front end and the DLLs it loads
rem   engine\  the inference services and the pipeline stages
rem   models\  where the exported ONNX graphs and body models live
rem   web\     the static front end
rem
rem options:
rem   --prefix DIR     install here instead of ^<tree^>\dist
rem   --build-dir DIR  configure here instead of ^<tree^>\native_engine\build_gpu
rem   --config NAME    Release (default) or Debug
rem   --target NAME    build one target instead of all of them
rem   --generator G    pass -G to cmake (default Visual Studio 17 2022)
rem   --arch NAME      pass -A to cmake (default x64)
rem   --clean          delete the build directory first
rem   --no-install     build only, skip cmake --install
rem   --help           this text
rem
rem The ONNX Runtime package must be the CUDA build for GPU inference; the CPU
rem build configures and links but every service falls back to the CPU provider.
setlocal enabledelayedexpansion
set "HERE=%~dp0"
set "HERE=%HERE:~0,-1%"

set "PREFIX=%HERE%\dist"
set "BUILD_DIR=%HERE%\native_engine\build_gpu"
set "CONFIG=Release"
set "TARGET="
set "GENERATOR=Visual Studio 17 2022"
set "ARCH=x64"
set "CLEAN=0"
set "INSTALL=1"
set "ORT_ARG="

:parse
if "%~1"=="" goto parsed
if /i "%~1"=="--help" goto usage
if /i "%~1"=="-h" goto usage
if /i "%~1"=="--prefix" ( set "PREFIX=%~2" & shift & shift & goto parse )
if /i "%~1"=="--build-dir" ( set "BUILD_DIR=%~2" & shift & shift & goto parse )
if /i "%~1"=="--config" ( set "CONFIG=%~2" & shift & shift & goto parse )
if /i "%~1"=="--target" ( set "TARGET=%~2" & shift & shift & goto parse )
if /i "%~1"=="--generator" ( set "GENERATOR=%~2" & shift & shift & goto parse )
if /i "%~1"=="--arch" ( set "ARCH=%~2" & shift & shift & goto parse )
if /i "%~1"=="--clean" ( set "CLEAN=1" & shift & goto parse )
if /i "%~1"=="--no-install" ( set "INSTALL=0" & shift & goto parse )
rem A bare argument is the ONNX Runtime package root; anything else starting
rem with a dash is a typo.
set "ARG=%~1"
if "!ARG:~0,1!"=="-" goto unknown_option
if not "%ORT_ARG%"=="" goto unknown_option
set "ORT_ARG=!ARG!"
shift
goto parse

:unknown_option
echo unknown option: %~1 1>&2
goto usage_error
:parsed

if "%ORT_ARG%"=="" if not "%ORT_DIR%"=="" set "ORT_ARG=%ORT_DIR%"
if "%ORT_ARG%"=="" if exist "%HERE%\sdk\onnxruntime\include\onnxruntime_cxx_api.h" (
    set "ORT_ARG=%HERE%\sdk\onnxruntime"
)
if not "%ORT_ARG%"=="" if not exist "%ORT_ARG%\include\onnxruntime_cxx_api.h" (
    echo not an ONNX Runtime package: "%ORT_ARG%\include\onnxruntime_cxx_api.h" is missing 1>&2
    echo pass the package root as the first argument, or set ORT_DIR 1>&2
    exit /b 1
)

if "%CLEAN%"=="1" (
    echo removing "%BUILD_DIR%"
    if exist "%BUILD_DIR%" rmdir /s /q "%BUILD_DIR%"
)

if defined GENERATOR (
    if "%ORT_ARG%"=="" (
        cmake -S "%HERE%\native_engine" -B "%BUILD_DIR%" -G "%GENERATOR%" -A "%ARCH%"
    ) else (
        cmake -S "%HERE%\native_engine" -B "%BUILD_DIR%" -G "%GENERATOR%" -A "%ARCH%" -DORT_DIR="%ORT_ARG%"
    )
) else (
    if "%ORT_ARG%"=="" (
        cmake -S "%HERE%\native_engine" -B "%BUILD_DIR%"
    ) else (
        cmake -S "%HERE%\native_engine" -B "%BUILD_DIR%" -DORT_DIR="%ORT_ARG%"
    )
)
if errorlevel 1 exit /b 1

if "%TARGET%"=="" (
    cmake --build "%BUILD_DIR%" --config "%CONFIG%" --parallel
) else (
    cmake --build "%BUILD_DIR%" --config "%CONFIG%" --parallel --target "%TARGET%"
)
if errorlevel 1 exit /b 1

if "%INSTALL%"=="1" (
    cmake --install "%BUILD_DIR%" --config "%CONFIG%" --prefix "%PREFIX%"
    if errorlevel 1 exit /b 1
    echo.
    echo installed to "%PREFIX%"
    echo start it with: "%PREFIX%\RGBMoCap.cmd"
)
exit /b 0

:usage
echo usage: build.cmd [ORT_DIR] [options]
echo.
echo   --prefix DIR     install here instead of ^<tree^>\dist
echo   --build-dir DIR  configure here instead of ^<tree^>\native_engine\build_gpu
echo   --config NAME    Release (default) or Debug
echo   --target NAME    build one target instead of all of them
echo   --generator G    pass -G to cmake (default Visual Studio 17 2022)
echo   --arch NAME      pass -A to cmake (default x64)
echo   --clean          delete the build directory first
echo   --no-install     build only, skip cmake --install
echo   --help           this text
exit /b 0

:usage_error
echo usage: build.cmd [ORT_DIR] [options]   (--help for the list)
exit /b 2
