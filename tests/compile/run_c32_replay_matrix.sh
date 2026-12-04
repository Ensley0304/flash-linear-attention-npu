#!/usr/bin/env bash
set -euo pipefail
python=${REPLAY_PYTHON:?set isolated Python executable}
for heads in 1 4; do
  for chunks in 2 3 5 9; do
    tokens=$((chunks*32))
    timeout 120 "$python" tests/check_chunk_kda_c32_replay.py --directory replay-build \
      --heads "$heads" --tokens "$tokens" --initial \
      --result "small-$heads-$tokens.json" >"small-$heads-$tokens.log" 2>&1
  done
done
if [[ "${C32_REPLAY_SMALL_ONLY:-0}" == 1 ]]; then exit 0; fi
for heads in 4 8; do
  for tokens in 16384 131072; do
    for route in dense varlen; do
      extra=()
      if [[ "$route" == varlen ]]; then extra+=(--varlen); fi
      if [[ "$route" == dense && "$heads" == 4 ]]; then extra+=(--quartet); fi
      timeout 300 "$python" tests/check_chunk_kda_c32_replay.py --directory replay-build \
        --heads "$heads" --tokens "$tokens" "${extra[@]}" \
        --result "$route-$heads-$tokens.json" >"$route-$heads-$tokens.log" 2>&1
    done
  done
done
