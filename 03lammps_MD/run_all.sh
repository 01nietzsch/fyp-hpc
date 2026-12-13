#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
STAGE="${1:?Supply model stage}"
status=0
for index in 00 01 02 03 04; do
  # Failure is an outcome in this comparison; retain logs and try the next start.
  if ! bash "$HERE/run_one.sh" "$STAGE" "$index"; then
    echo "FAILED or skipped: $STAGE/start_$index" >&2
    status=1
  fi
done
exit "$status"
