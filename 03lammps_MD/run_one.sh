#!/usr/bin/env bash
set -euo pipefail
: "${LMP:?Set LMP to the absolute path of the newly compiled lmp}"
HERE="$(cd "$(dirname "$0")" && pwd)"
STAGE="${1:?Supply baseline, H_transfer, plateau, or baseline_more_epochs}"
INDEX="${2:-00}"
case "$STAGE" in baseline|H_transfer|plateau|baseline_more_epochs) ;; *) exit 2 ;; esac
case "$INDEX" in 00|01|02|03|04) ;; *) exit 2 ;; esac
cd "$HERE/runs/$STAGE/start_$INDEX"
test -s control.inp
if [[ -e dump.out || -e log.lammps || -e screen.log ]]; then
  echo 'Existing MD outputs detected; archive them before a new run.' >&2
  exit 1
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
"$LMP" -in control.inp 2>&1 | tee screen.log
