@echo off
rem Builds Unsloth's llama.cpp (source b13075-mix-55ce265) with CUDA and the changes in b13075-8gb-opt.patch.
rem Usage: build.cmd <path to the llama.cpp source folder> [CUDA architecture]
rem   CUDA architecture: 89 = RTX 40 series (default), 86 = RTX 30 series, 75 = RTX 20 series.
rem Needs: Visual Studio 2022 Build Tools (C++), CUDA 12.8, CMake, Ninja, git.
setlocal
if "%~1"=="" ( echo Usage: build.cmd ^<llama.cpp source folder^> [CUDA architecture: 89, 86 or 75] & exit /b 1 )
set CUDA_ARCH=%~2
if "%CUDA_ARCH%"=="" set CUDA_ARCH=89
set PATCH=%~dp0b13075-8gb-opt.patch
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
set PATH=%CUDA_PATH%\bin;%PATH%
cd /d "%~1" || exit /b 1
rem Apply the patch once. If it was applied by an earlier run, the reverse check succeeds and this step is skipped.
git apply --check "%PATCH%" 2>nul && goto apply_patch
git apply --reverse --check "%PATCH%" 2>nul && goto patched
echo The patch does not apply: use the b13075-mix-55ce265 source.
exit /b 1
:apply_patch
git apply "%PATCH%" || exit /b 1
echo Patch applied.
goto build
:patched
echo Patch already applied, skipping.
:build
rem GGML_NATIVE builds for this CPU. GGML_BMI2 turns on the faster IQ2_S path from the patch.
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH% -DGGML_NATIVE=ON -DGGML_BMI2=ON ^
  -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF || exit /b 1
cmake --build build -j 8 --target llama-server llama-bench || exit /b 1
echo Done: build\bin\llama-server.exe
