@echo off
setlocal
set "ROOT=%~dp0.."
set "TEMP=%ROOT%\build\tmp"
set "TMP=%ROOT%\build\tmp"
if not exist "%TEMP%" mkdir "%TEMP%"
call Z:\Xilinx\Vitis_HLS\2022.2\settings64.bat
cd /d "%ROOT%\build"
start "" /belownormal /b /wait cmd /c vitis_hls -f "%~dp0build.tcl" -tclargs %*
exit /b %errorlevel%
