#!/usr/bin/env bash
cd /data/codex-kda-c32-pool-lag-20261204
source /usr/local/Ascend/cann-9.3.0.P009/set_env.sh
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=1 KDA_REPLAY_PROGRESS=1 KDA_HARNESS_STACK=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/cache" TORCH_EXTENSIONS_DIR="$PWD/extensions"
py=/data/codex-kda-c32-output-lag-20261203/venv-output-lag/bin/python
common=(--old /data/codex-kda-c32-bulk-l0-20261204/replay-sync-build
 --bulk /data/codex-kda-c32-bulk-l0-20261204/bulk-build
 --slots /data/codex-kda-c32-slots-b-20261204/slots-build
 --bridges /data/codex-kda-c32-bridge-20261204/delta-v1 --card 0 --chip 1)
"$py" tests/profile_chunk_kda_c32_output_lag.py "${common[@]}" --candidate fixed8-v1 --output fixed8-reverse-a3-phy1 --reverse >fixed8-reverse-a3-phy1.log 2>&1
"$py" tests/profile_chunk_kda_c32_fixed8_eight.py "${common[@]}" --fixed8 fixed8-v1 --output fixed8-eight-a3-phy1 --accuracy fixed8-accuracy-a3 --fallback-accuracy /data/codex-kda-c32-bridge-20261204/delta-accuracy-full-v1 --reference /data/codex-kda-c32-bridge-20261204/reference --case-file /data/codex-kda-c32-output-lag-20261203/repo/tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json >fixed8-eight-a3-phy1.log 2>&1
"$py" tests/profile_chunk_kda_c32_output_lag.py "${common[@]}" --candidate fixed8-causal-v1 --output fixed8-causal-short-a3 --worker --short --trace >fixed8-causal-short-a3.log 2>&1
"$py" tests/profile_chunk_kda_c32_output_lag.py "${common[@]}" --candidate fixed8-causal-v1 --output fixed8-causal-full-a3-phy1 --trace >fixed8-causal-full-a3-phy1.log 2>&1
"$py" tests/decode_chunk_kda_c32_slots_trace.py fixed8-causal-full-a3-phy1/t16384-zero.json fixed8-causal-full-a3-phy1/t131072-zero.json >fixed8-causal-decode.log 2>&1
