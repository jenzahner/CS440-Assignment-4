#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "Python 3.10 or newer is required, found " + sys.version.split()[0])'
"$PYTHON" -m venv .venv || { echo "Could not create .venv. On Ubuntu or Debian run: sudo apt install python3-venv"; exit 1; }
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name cs440-hw4 --display-name 'CS440 HW4'
echo 'Done. Select the CS440 HW4 kernel in Jupyter or VS Code.'
