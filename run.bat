@echo off
setlocal
cd /d "%~dp0"

set "VENV_PY=.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [Hand Effects] Menyiapkan virtual environment untuk pertama kali...
    where py >nul 2>&1
    if %errorlevel%==0 (
        py -3.12 -m venv .venv 2>nul
        if not exist "%VENV_PY%" (
            py -3 -m venv .venv
        )
    ) else (
        python -m venv .venv
    )

    if not exist "%VENV_PY%" (
        echo [ERROR] Python 3.10 - 3.12 tidak ditemukan. Install Python dari https://www.python.org/downloads/
        pause
        exit /b 1
    )

    echo [Hand Effects] Menginstal dependensi ^(mediapipe, opencv-python, numpy^)...
    "%VENV_PY%" -m pip install --upgrade pip
    "%VENV_PY%" -m pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo [ERROR] Gagal menginstal dependensi.
        pause
        exit /b 1
    )
) else (
    "%VENV_PY%" -c "import cv2, mediapipe, numpy" >nul 2>&1
    if %errorlevel% neq 0 (
        echo [Hand Effects] Melengkapi dependensi yang belum terpasang...
        "%VENV_PY%" -m pip install -r requirements.txt
        if %errorlevel% neq 0 (
            echo [ERROR] Gagal menginstal dependensi.
            pause
            exit /b 1
        )
    )
)

echo [Hand Effects] Menjalankan aplikasi... ^(Tekan 'q' atau 'ESC' di jendela kamera untuk keluar^)
"%VENV_PY%" hand_effects.py %*
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Aplikasi berhenti dengan kode error %errorlevel%.
    pause
    exit /b %errorlevel%
)
