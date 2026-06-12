@echo off
chcp 65001 >nul
title AUTHENTIC.ME - Enrollment
echo ============================================================
echo   AUTHENTIC.ME - Setup automatico ed enrollment
echo ============================================================
echo.
echo [1/3] Verifico cartella Desktop\authenticme...
set DEST=%USERPROFILE%\Desktop\authenticme
if not exist "%DEST%" mkdir "%DEST%"
xcopy /E /I /Y /Q "%~dp0*.py" "%DEST%\" >nul
cd /d "%DEST%"
echo OK. Sono in: %CD%
echo.
echo [2/3] Reinstallo MediaPipe completo (0.10.21, con dipendenze corrette)...
echo       Questo richiede 1-2 minuti per scaricare ~150MB.
pip uninstall mediapipe -y --quiet
pip install mediapipe==0.10.21 --quiet
echo OK.
echo.
echo [3/3] AVVIO ENROLLMENT - durata 2 minuti
echo ------------------------------------------------------------
echo.
echo  Quando si apre la webcam:
echo    - parla naturalmente per 2 minuti
echo    - racconta la tua giornata, descrivi la stanza, qualsiasi cosa
echo    - guarda lo schermo ma muovi la testa normalmente
echo    - premi Q se vuoi annullare
echo.
echo  Pronto in 3 secondi...
timeout /t 3 /nobreak >nul
python enroll.py --name enrico
echo.
echo ============================================================
echo   ENROLLMENT TERMINATO
echo ============================================================
echo.
pause
