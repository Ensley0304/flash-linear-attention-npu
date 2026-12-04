#!/usr/bin/env bash
cd /data/codex-kda-c32-pool-lag-20261204
source /usr/local/Ascend/cann-9.3.0.P009/set_env.sh
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=13 KDA_REPLAY_PROGRESS=1 KDA_HARNESS_STACK=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/cache" TORCH_EXTENSIONS_DIR="$PWD/extensions"
py=/data/codex-kda-c32-output-lag-20261203/venv-output-lag/bin/python
FIXED_BUILD_DIR=fixed8-v1 bash tests/compile/build_c32_fixed8_lag.sh >build-fixed8-v1.log 2>&1
common=(--old /data/codex-kda-c32-bulk-l0-20261204/replay-sync-build
 --bulk /data/codex-kda-c32-bulk-l0-20261204/bulk-build
 --slots /data/codex-kda-c32-slots-b-20261204/slots-build
 --bridges /data/codex-kda-c32-bridge-20261204/delta-v1
 --candidate fixed8-v1 --card 6 --chip 1)
"$py" tests/profile_chunk_kda_c32_output_lag.py "${common[@]}" --output fixed8-short-a3 --worker --short >fixed8-short-a3.log 2>&1
"$py" tests/profile_chunk_kda_c32_output_lag.py "${common[@]}" --output fixed8-full-a3 >fixed8-full-a3.log 2>&1
"$py" tests/profile_chunk_kda_c32_output_lag.py "${common[@]}" --output fixed8-reverse-a3 --reverse >fixed8-reverse-a3.log 2>&1
