#!/usr/bin/env bash
cd /data/codex-kda-c32-prepare-batch-20261204
source /usr/local/Ascend/cann-9.3.0.P009/set_env.sh
set -euo pipefail
unset ASCEND_RT_VISIBLE_DEVICES ASCEND_VISIBLE_DEVICES
export PYTHONDONTWRITEBYTECODE=1
py=/data/codex-kda-c32-output-lag-20261203/venv-output-lag/bin/python
for cfg in old ab;do
 msprof op simulator --soc-version=Ascend910_9362 --kernel-name="chunk_kda_c32_prepare_${cfg}_service*" \
  --launch-count=1 --core-id=0 --timeout=5 --output="sim-$cfg-v1" \
  "$py" tests/run_chunk_kda_c32_prepare_sim.py /data/codex-kda-c32-bulk-l0-20261204/replay-sync-build/libreplay_acl.so \
  "$PWD/build-v1/$cfg/service.o" "chunk_kda_c32_prepare_${cfg}_service" >"sim-$cfg-v1.log" 2>&1
done
