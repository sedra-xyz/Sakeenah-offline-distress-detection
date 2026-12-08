@echo off
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_gemini.ps1" -Model gemini-3.5-flash-lite -Rpm 14
