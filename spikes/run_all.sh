#!/usr/bin/env bash
# Run every spike with the current interpreter and write one output file per script.
# Usage: spikes/run_all.sh OUT_DIR [PYTHON]   (PYTHON defaults to `python`)
# Needs network for spike_misc.py (tiktoken encoding download) and spike_hf.py (hub lookup of a missing id).
set -u
out="${1:?usage: run_all.sh OUT_DIR [PYTHON]}"
py="${2:-python}"
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$out"
export ANONYMIZED_TELEMETRY=False HF_HUB_DISABLE_TELEMETRY=1
status=0
for f in "$here"/spike_*.py; do
  b="$(basename "$f" .py)"
  ( cd "${TMPDIR:-/tmp}" && timeout 170 "$py" "$f" ) >"$out/$b.txt" 2>&1
  rc=$?
  echo "exit=$rc" >>"$out/$b.txt"
  [ "$rc" -eq 0 ] || status=1
  echo "$b: exit=$rc"
done
exit $status
