@echo off
title Smart Park - Demo Launcher
cd /d "%~dp0"

echo ============================================================
echo   SMART PARK - starting the demo
echo ============================================================
echo.

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] venv\Scripts\python.exe not found. Run this file from the smart_park folder.
    pause
    exit /b 1
)

echo [1/5] Stopping any old Smart Park servers...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Get-NetTCPConnection -LocalPort 8000,1025,8025 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }; Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*uvicorn api.main*' -or $_.CommandLine -like '*local_mail_server*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
timeout /t 2 /nobreak >nul

echo [2/5] Starting the local mail server (window: "Smart Park - Mail Server")...
start "Smart Park - Mail Server" cmd /k "venv\Scripts\python.exe scripts\local_mail_server.py"

echo [3/5] Starting the Smart Park server (window: "Smart Park - Server")...
start "Smart Park - Server" cmd /k "venv\Scripts\python.exe -m uvicorn api.main:app --port 8000"

echo [4/5] Waiting for the models to load (usually 20-40 seconds)...
set /a tries=0
:wait
set /a tries+=1
curl -s -o nul http://localhost:8000/api/system/status
if not errorlevel 1 goto ready
if %tries% geq 90 (
    echo [ERROR] The server did not start. Look at the "Smart Park - Server" window for the error.
    pause
    exit /b 1
)
timeout /t 2 /nobreak >nul
goto wait

:ready
echo       Server is up.
echo [5/5] Opening the dashboard, the mail inbox and the demo photo folder...
start "" "http://localhost:8000"
start "" "http://localhost:8025"
start "" explorer "%~dp0demo"

echo.
echo ============================================================
echo   READY
echo   Dashboard : http://localhost:8000   (press Ctrl+Shift+R once)
echo   Mail inbox: http://localhost:8025
echo   Photo     : demo\faculty_parking.jpg
echo.
echo   Demo: Detect Violations - upload the photo - Run Detection
echo         - "Confirm all filled plates and notify owners"
echo.
echo   To stop everything later, run stop_demo.bat
echo ============================================================
echo.
pause
