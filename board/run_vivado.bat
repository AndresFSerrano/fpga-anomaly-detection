@echo off
setlocal
set "ROOT=%~dp0.."
set "TEMP=%ROOT%\build\tmp"
set "TMP=%ROOT%\build\tmp"
set "NoDefaultCurrentDirectoryInExePath="
set "ARGS=%*"
if "%~1"=="" set "ARGS=rf19_100_probe results/stage3/anomaly_trigger_ip.zip 100 bd impl explore overlay"
if "%~1"=="student" set "ARGS=student_100_probe results/stage5/anomaly_trigger_ip.zip 100 bd impl overlay"
if "%~1"=="student_bram" set "ARGS=student_bram_100_probe results/stage6/anomaly_trigger_ip.zip 100 bd impl overlay"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%ROOT%\build\vivado" mkdir "%ROOT%\build\vivado"
call Z:\Xilinx\Vivado\2022.2\settings64.bat
cd /d "%ROOT%\build\vivado"
start "" /belownormal /b /wait cmd /c vivado -mode batch -nojournal -log vivado.log -source "%~dp0overlay.tcl" -tclargs %ARGS%
exit /b %errorlevel%
