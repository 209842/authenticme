@echo off
chcp 65001 >nul
title AUTHENTIC.ME - Verify
cd /d "%USERPROFILE%\Desktop\authenticme"
echo Verifica live (30 secondi). Si aprira' la webcam, parla naturalmente.
echo.
timeout /t 2 /nobreak >nul
python verify.py --against signatures\enrico.signature.json --duration 30 --explain
echo.
pause
