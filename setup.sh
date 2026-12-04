#!/usr/bin/env bash
# One-time setup for the full pipeline. The offline demo needs no setup.
set -e
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip >/dev/null
pip install -r requirements.txt
echo
echo "Setup complete. Offline demo (no key needed):  python demo/run_demo.py"
