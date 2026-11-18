@echo off
rem Start RGB MoCap: the front end serves the browser UI on loopback and opens it.
rem
rem   RGBMoCap.cmd            start the app and open the browser
rem   RGBMoCap.cmd <args...>  pass the arguments to mocap_server (developer use)
rem
rem Keep this window open while the app runs; closing it stops the server. The
rem console shows the pipeline as it runs, and every start writes its own file
rem under log\.
setlocal
chcp 65001 >nul
title RGB MoCap
set "HERE=%~dp0"
set "HERE=%HERE:~0,-1%"
set "SERVER=%HERE%\bin\mocap_server.exe"
if not exist "%SERVER%" (
    echo Cannot find "%SERVER%".
    echo Build the application first with build.cmd, or use an installed layout.
    pause
    exit /b 1
)
if not exist "%HERE%\models\graphs" (
    echo Note: models\graphs is missing. Put the exported ONNX graphs there.
)
if "%~1"=="" (
    "%SERVER%" --root "%HERE%" --open
) else (
    "%SERVER%" --root "%HERE%" %*
)
exit /b %errorlevel%
