#!/usr/bin/env bash
cd /data/codex-kda-c32-pool-lag-20261204
source /usr/local/Ascend/cann-9.3.0.P009/set_env.sh
set -euo pipefail
unset ASCEND_RT_VISIBLE_DEVICES ASCEND_VISIBLE_DEVICES
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$PWD/sim-cache"
py=/data/codex-kda-c32-output-lag-20261203/venv-output-lag/bin/python
msprof op simulator --soc-version=Ascend910_9362 \
 --kernel-name='slots_probe_128_false_true*' --launch-count=1 --core-id=0 --timeout=5 \
 --output=component-lag-sim-v1 "$py" tests/run_chunk_kda_c32_slots_sim.py \
 /data/codex-kda-c32-bulk-l0-20261204/replay-sync-build/libreplay_acl.so \
 "$PWD/component-lag-v1/probe_128_false_true.o" 4
