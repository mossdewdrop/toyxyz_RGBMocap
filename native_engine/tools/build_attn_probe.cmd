@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >/dev/null
cl /nologo /std:c++17 /O2 /EHsc /I ort_gpu\include tools\attn_probe.cpp /Fe:gpu_run\attn_probe.exe /link /LIBPATH:ort_gpu\lib onnxruntime.lib
