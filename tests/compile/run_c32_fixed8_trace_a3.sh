#!/usr/bin/env bash
cd /data/codex-kda-c32-pool-lag-20261204
source /usr/local/Ascend/cann-9.3.0.P009/set_env.sh
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=7 KDA_REPLAY_PROGRESS=1 KDA_HARNESS_STACK=1 PYTHONDONTWRITEBYTECODE=1
py=/data/codex-kda-c32-output-lag-20261203/venv-output-lag/bin/python
"$py" tests/profile_chunk_kda_c32_output_lag.py \
 --old /data/codex-kda-c32-bulk-l0-20261204/replay-sync-build \
 --bulk /data/codex-kda-c32-bulk-l0-20261204/bulk-build \
 --slots /data/codex-kda-c32-slots-b-20261204/slots-build \
 --bridges /data/codex-kda-c32-bridge-20261204/delta-v1 \
 --candidate fixed8-causal-v1 --trace-reference fixed8-v1 --trace \
 --card 3 --chip 1 --output fixed8-causal-a3-phy7
"$py" tests/decode_chunk_kda_c32_slots_trace.py fixed8-causal-a3-phy7/t16384-zero-trace.json fixed8-causal-a3-phy7/t131072-zero-trace.json
