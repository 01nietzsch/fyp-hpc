#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
"${PYTHON:-python}" export_response.py --ckpt checkpoints/response_best.ckpt --method trace
"${PYTHON:-python}" validate_export.py
