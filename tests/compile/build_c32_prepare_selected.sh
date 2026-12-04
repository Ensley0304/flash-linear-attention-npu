#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source CANN}"
out=${PREPARE_SELECTED_BUILD_DIR:-selected-ab};mkdir -p "$out";pids=()
for cfg in old g gl dgl l;do
 d=false;g=false;l=false;slots=true;bulk=true
 case "$cfg" in old)slots=false;bulk=false;;g)g=true;;gl)g=true;l=true;;dgl)d=true;g=true;l=true;;l)l=true;;esac
 mkdir -p "$out/$cfg"
 for spec in full:0 capture:1;do
  name=${spec%:*};mode=${spec#*:}
  bisheng -xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 --cce-aicore-only \
   -I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include" -I"$ASCEND_HOME_PATH/asc/include/basic_api" \
   -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api" \
   -DKDA_C32_PREPARE_QK_BATCH=true -DKDA_C32_FACTOR_SUB_BATCH=true -DREPLAY_MODE="$mode" \
   -DKDA_REPLAY_SYNC_BASE=1 -DKDA_C32_BULK_COPY="$bulk" -DKDA_C32_SLOT_PIPELINE="$slots" \
   -DKDA_D_BRIDGE_BF16="$d" -DKDA_EARLY_GAMMA="$g" -DKDA_DELTA_BRIDGE_BF16="$l" \
   -DREPLAY_ENTRY="chunk_kda_c32_prepare_ab_${cfg}_$name" \
   -c tests/compile/chunk_kda_c32_replay.cpp -o "$out/$cfg/$name.o" >"$out/$cfg/$name.log" 2>&1 & pids+=("$!")
 done
done
status=0;for pid in "${pids[@]}";do wait "$pid" || status=1;done
[[ $status == 0 ]] || { cat "$out"/*/*.log;exit 1; }
sha256sum "$out"/*/*.o > "$out/sha256.txt"
