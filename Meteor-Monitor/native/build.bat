@echo off
REM Build mmdetect.exe: C++ core + CUDA batch fitter, one binary.
REM Requires the CUDA toolkit (nvcc) and a Visual Studio C++ toolset.
setlocal
set VCVARS=D:/Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat
if not exist "%VCVARS%" (
  echo [build] vcvars64.bat not found at %VCVARS%
  echo [build] edit VCVARS in this file
  exit /b 1
)
call "%VCVARS%" >nul 2>&1
nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler "/openmp /O2 /utf-8" ^
     -o mmdetect.exe mmdetect.cpp fit_cpu.cpp fit_gpu.cu
if errorlevel 1 (echo [build] FAILED & exit /b 1)
echo [build] OK
