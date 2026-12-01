#!/usr/bin/env bash
# One command to run the demo from a fresh clone:  bash demo.sh
# Creates .venv and installs the pinned requirements the first time, then starts the app.
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "Python 3.11 or newer is required."; exit 1; }
  python3 -m venv .venv
fi
if ! .venv/bin/python -c "import gradio, torch, torchvision, medmnist" 2>/dev/null; then
  .venv/bin/python -m ensurepip --upgrade >/dev/null 2>&1 || true
  .venv/bin/python -m pip install -r requirements.txt
fi
echo "Starting the demo. Open the local URL printed below (Ctrl+C to stop)."
exec .venv/bin/python app.py
