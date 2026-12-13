#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
STAGE="${1:?Usage: bash train_stage.sh baseline|H_transfer|plateau|baseline_more_epochs [MACE options]}"
shift
case "$STAGE" in baseline|H_transfer|plateau|baseline_more_epochs) ;; *) exit 2 ;; esac
cd "$HERE/$STAGE"
test -f config.yaml || { echo 'Run prepare_training.py first'; exit 1; }
if [[ -e train.log || -d models || -d checkpoints ]]; then
  echo 'Existing run detected; archive it or explicitly arrange a checkpoint resume. Nothing overwritten.' >&2
  exit 1
fi
case "$STAGE" in
  H_transfer|baseline_more_epochs) test -s ../baseline/models/baseline.model ;;
  plateau) test -s ../H_transfer/models/H_transfer.model ;;
esac
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
"${PYTHON:-python}" -m mace.cli.run_train --config config.yaml --device "${DEVICE:-cpu}" "$@" 2>&1 | tee train.log
test -s "models/$STAGE.model"
