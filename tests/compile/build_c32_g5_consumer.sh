#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source target CANN}"
out=${G5_CONSUMER_DIR:-consumer-build};mkdir -p "$out";pids=()
for policy in 0 1 2;do
 for modeSpec in ho:2 h:3;do
  name=${modeSpec%:*};mode=${modeSpec#*:};key=p${policy}_${name}
  bisheng -xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 --cce-aicore-only \
   -I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include" -I"$ASCEND_HOME_PATH/asc/include/basic_api" \
   -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api" \
   -DKDA_C32_NEXT_INPUT_POLICY="$policy" -DKDA_G5_SINGLE_CONSUMER_PROBE=1 -DREPLAY_MODE="$mode" \
   -DKDA_REPLAY_SYNC_BASE=1 -DKDA_C32_BULK_COPY=true -DKDA_C32_SLOT_PIPELINE=true \
   -DKDA_D_BRIDGE_BF16=true -DKDA_EARLY_GAMMA=true -DKDA_DELTA_BRIDGE_BF16=true \
   -DREPLAY_ENTRY="chunk_kda_c32_g5_consumer_${key}" \
   -c tests/compile/chunk_kda_c32_replay.cpp -o "$out/$key.o" >"$out/$key.log" 2>&1 &pids+=("$!")
 done
done
status=0;for pid in "${pids[@]}";do wait "$pid" || status=1;done
[[ $status == 0 ]] || { cat "$out"/*.log;exit 1; }
sha256sum "$out"/*.o >"$out/sha256.txt"
