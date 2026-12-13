#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
for stage in baseline H_transfer plateau; do
  bash "$HERE/train_stage.sh" "$stage"
done
