@echo off
setlocal
set "ROOT=%~dp0.."
set "TEMP=%ROOT%\build\tmp"
set "TMP=%ROOT%\build\tmp"
set "ARGS=%*"
if "%~1"=="" set "ARGS=anomaly_trigger trigger_final csim synth cosim export"
if not exist "%TEMP%" mkdir "%TEMP%"
call Z:\Xilinx\Vitis_HLS\2022.2\settings64.bat
cd /d "%ROOT%\build"
start "" /belownormal /b /wait cmd /c vitis_hls -f "%~dp0build.tcl" -tclargs %ARGS%
exit /b %errorlevel%
