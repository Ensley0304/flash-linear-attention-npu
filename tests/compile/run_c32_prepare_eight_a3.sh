#!/usr/bin/env bash
cd /data/codex-kda-c32-prepare-batch-20261204
source /usr/local/Ascend/cann-9.3.0.P009/set_env.sh
set -euo pipefail
export KDA_REPLAY_PROGRESS=1 KDA_HARNESS_STACK=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/cache" TORCH_EXTENSIONS_DIR="$PWD/extensions"
py=/data/codex-kda-c32-output-lag-20261203/venv-output-lag/bin/python
common=(--old /data/codex-kda-c32-bulk-l0-20261204/replay-sync-build
 --bulk /data/codex-kda-c32-bulk-l0-20261204/bulk-build
 --slots /data/codex-kda-c32-slots-b-20261204/slots-build
 --bridges /data/codex-kda-c32-bridge-20261204/delta-v1
 --batch build-v1 --selected selected-ab-v1
 --precision /data/codex-kda-c32-bridge-20261204/delta-accuracy-full-v1
 --reference /data/codex-kda-c32-bridge-20261204/reference
 --case-file /data/codex-kda-c32-output-lag-20261203/repo/tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json)
tag=${PREPARE_REPLAY_TAG:-repro-$(date +%Y%m%d-%H%M%S)}
"$py" tests/launch_c32_idle_a3.py --output "$tag-eight" -- "$py" \
 tests/profile_chunk_kda_c32_prepare_eight.py "${common[@]}" --preflight --reverse-fixed --lag-stack --fp64-h8 >"$tag-eight.log" 2>&1
