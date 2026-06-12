@echo off
chcp 65001 >nul
title AUTHENTIC.ME - Fix MediaPipe
echo ============================================================
echo   FIX: reinstallo MediaPipe in una versione stabile
echo ============================================================
echo.
echo Questo risolve l'errore "module 'mediapipe' has no attribute 'solutions'"
echo dovuto a una versione troppo recente che ha rimosso l'API legacy.
echo.
echo Disinstallo eventuale mediapipe esistente...
pip uninstall mediapipe mediapipe-silicon mediapipe-nightly -y
echo.
echo Installo mediapipe 0.10.14 (versione stabile con .solutions)...
pip install mediapipe==0.10.14
echo.
echo ============================================================
echo   FIX COMPLETATO. Ora doppio click su START.bat per riavviare
echo ============================================================
pause
