@echo off
chcp 65001 >nul
title AUTHENTIC.ME - GUI
set DEST=%USERPROFILE%\Desktop\authenticme
if not exist "%DEST%" mkdir "%DEST%"

echo Sincronizzo file sul Desktop...
xcopy /Y /Q "%~dp0*.py"        "%DEST%\" >nul 2>nul
xcopy /Y /Q "%~dp0*.bat"       "%DEST%\" >nul 2>nul
xcopy /Y /Q "%~dp0*.md"        "%DEST%\" >nul 2>nul
xcopy /Y /Q "%~dp0*.txt"       "%DEST%\" >nul 2>nul
xcopy /Y /Q "%~dp0LICENSE"     "%DEST%\" >nul 2>nul
xcopy /Y /Q "%~dp0.gitignore"  "%DEST%\" >nul 2>nul
cd /d "%DEST%"

echo Verifico dipendenze GUI (customtkinter, Pillow)...
python -c "import customtkinter, PIL" 2>nul
if errorlevel 1 (
    echo Installo customtkinter e Pillow...
    pip install customtkinter Pillow --quiet
)

echo Avvio AUTHENTIC.ME...
python app.py
if errorlevel 1 (
    echo.
    echo Errore durante l'avvio. Lascio il terminale aperto per debug.
    pause
)
