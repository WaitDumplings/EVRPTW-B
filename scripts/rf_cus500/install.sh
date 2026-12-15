#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=''

python - <<'PY'
import platform
import sys

if (sys.version_info[:2] != (3, 11) or sys.platform != "linux"
        or platform.machine() != "x86_64" or sys.prefix == sys.base_prefix):
    raise SystemExit("Activate a dedicated Linux x86_64 Python 3.11 venv before installing")
PY
python -m pip install --timeout 120 --no-deps --require-hashes \
    -r scripts/rf_cus500/requirements-cu126.txt \
    -r scripts/rf_cus500/requirements-routefinder.txt
python -m pip install --timeout 120 --no-deps \
    'routefinder @ git+https://github.com/ai4co/routefinder.git@cc3ab078650e8db62c0562a60f421defe38d5ae3'
python -m pip check
python -m scripts.rf_cus500.verify
