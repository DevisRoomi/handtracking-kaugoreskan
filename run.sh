#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

VENV_PY=".venv/bin/python"

if [ ! -x "$VENV_PY" ]; then
    echo "[Hand Effects] Menyiapkan virtual environment..."
    if command -v python3 >/dev/null 2>&1; then
        python3 -m venv .venv
    else
        python -m venv .venv
    fi
    "$VENV_PY" -m pip install --upgrade pip
    "$VENV_PY" -m pip install -r requirements.txt
elif ! "$VENV_PY" -c "import cv2, mediapipe, numpy" >/dev/null 2>&1; then
    echo "[Hand Effects] Melengkapi dependensi..."
    "$VENV_PY" -m pip install -r requirements.txt
fi

echo "[Hand Effects] Menjalankan aplikasi... (Tekan 'q' atau 'ESC' untuk keluar)"
exec "$VENV_PY" hand_effects.py "$@"
