#!/usr/bin/env bash
set -euo pipefail
PY=/data/codex-kda-c32-output-lag-20261203/venv-output-lag/bin/python
OLD=${OLD_DIR:-replay-sync-build}
BULK=${BULK_DIR:-bulk-build}
SHORT=${SHORT_DIR:-bulk-short}
extra=(); if [[ "${REPLAY_SYNC_BASE:-0}" == 1 ]]; then extra+=(--sync-base); fi
if [[ -n "${SLOT_DIR:-}" ]]; then extra+=(--slot-directory "$SLOT_DIR"); fi
mkdir -p "$SHORT"
for h in 1 4; do
  for chunks in 2 3 5 9; do
    "$PY" tests/check_chunk_kda_c32_replay.py --directory "$OLD" \
      --core-bulk-directory "$BULK" --heads "$h" --tokens "$((chunks*32))" \
      --initial --repeat 1 "${extra[@]}" --result "$SHORT/h${h}-c${chunks}.json" \
      >"$SHORT/h${h}-c${chunks}.log" 2>&1
  done
done
for chunks in 2 3 5 9; do
  "$PY" tests/check_chunk_kda_c32_replay.py --directory "$OLD" \
    --core-bulk-directory "$BULK" --heads 4 --tokens "$((chunks*32))" \
    --quartet --repeat 1 "${extra[@]}" --result "$SHORT/quartet-c${chunks}.json" \
    >"$SHORT/quartet-c${chunks}.log" 2>&1
done
