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
 --bridges /data/codex-kda-c32-bridge-20261204/delta-v1 --batch build-v1)
tag=${PREPARE_REPLAY_TAG:-repro-$(date +%Y%m%d-%H%M%S)}
for phase in short full reverse;do
 extra=();[[ $phase == short ]] && extra=(--worker --short)
 [[ $phase == reverse ]] && extra=(--reverse)
 "$py" tests/launch_c32_idle_a3.py --output "$tag-$phase" -- "$py" \
  tests/profile_chunk_kda_c32_prepare_batch.py "${common[@]}" "${extra[@]}" >"$tag-$phase.log" 2>&1
done
