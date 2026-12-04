#!/usr/bin/env bash
set -euo pipefail
PY=/data/codex-kda-c32-output-lag-20261203/venv-output-lag/bin/python
OLD=${OLD_DIR:-replay-sync-build}
extra=(); if [[ "${REPLAY_SYNC_BASE:-0}" == 1 ]]; then extra+=(--sync-base); fi
mkdir -p bulk-short
for h in 1 4; do
  for chunks in 2 3 5 9; do
    "$PY" tests/check_chunk_kda_c32_replay.py --directory "$OLD" \
      --core-bulk-directory bulk-build --heads "$h" --tokens "$((chunks*32))" \
      --initial --repeat 1 "${extra[@]}" --result "bulk-short/h${h}-c${chunks}.json" \
      >"bulk-short/h${h}-c${chunks}.log" 2>&1
  done
done
for chunks in 2 3 5 9; do
  "$PY" tests/check_chunk_kda_c32_replay.py --directory "$OLD" \
    --core-bulk-directory bulk-build --heads 4 --tokens "$((chunks*32))" \
    --quartet --repeat 1 "${extra[@]}" --result "bulk-short/quartet-c${chunks}.json" \
    >"bulk-short/quartet-c${chunks}.log" 2>&1
done
