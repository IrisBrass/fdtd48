@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cd /d D:\Iris\acoustics\fdtd48
nvcc -O3 -arch=sm_86 -allow-unsupported-compiler fdtd48.cu -o fdtd48.exe
