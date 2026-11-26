@echo off
rem Builds Unsloth's llama.cpp (source b12722-mix-f1c70ea) with CUDA for the RTX 4060 and the faster CPU kernels.
rem Usage: build.cmd <path to the llama.cpp source folder>
rem Needs: Visual Studio 2022 Build Tools (C++), CUDA 12.8, CMake, Ninja, git.
setlocal
if "%~1"=="" ( echo Usage: build.cmd ^<llama.cpp source folder^> & exit /b 1 )
set PATCH=%~dp0iq1s-iq2s-avx2.patch
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
set PATH=%CUDA_PATH%\bin;%PATH%
cd /d "%~1" || exit /b 1
git apply --check "%PATCH%" 2>nul && git apply "%PATCH%"
rem CUDA arch 89 = RTX 40 series. GGML_BMI2 turns on the faster IQ2_S path.
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_NATIVE=ON -DGGML_BMI2=ON ^
  -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF || exit /b 1
cmake --build build -j 8 --target llama-server llama-bench || exit /b 1
echo Done: build\bin\llama-server.exe
