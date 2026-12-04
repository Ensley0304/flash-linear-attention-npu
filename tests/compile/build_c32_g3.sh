#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source CANN}"
out=${G3_BUILD_DIR:-g3-build};mkdir -p "$out";pids=()
for cfg in ${G3_CONFIGS:-gl_base g_ab dgl_ab old_base l_ab};do
 route=${cfg%_*};ab=false;[[ $cfg == *_ab ]] && ab=true
 d=false;g=false;l=false;slots=true;bulk=true
 case "$route" in old)slots=false;bulk=false;;g)g=true;;gl)g=true;l=true;;dgl)d=true;g=true;l=true;;l)l=true;;*)exit 2;;esac
 mkdir -p "$out/$cfg"
 for spec in ${G3_MODES:-full:0 capture:1 ho:2 h:3 prepare:4};do
  name=${spec%:*};mode=${spec#*:}
  bisheng -xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 --cce-aicore-only \
   -I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include" -I"$ASCEND_HOME_PATH/asc/include/basic_api" \
   -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api" \
   -DKDA_C32_PREPARE_QK_BATCH="$ab" -DKDA_C32_FACTOR_SUB_BATCH="$ab" -DKDA_C32_INDEPENDENT_Y_INPUTS="${G3_INDEPENDENT_Y:-true}" \
   -DREPLAY_MODE="$mode" -DKDA_REPLAY_SYNC_BASE=1 -DKDA_C32_BULK_COPY="$bulk" -DKDA_C32_SLOT_PIPELINE="$slots" \
   -DKDA_D_BRIDGE_BF16="$d" -DKDA_EARLY_GAMMA="$g" -DKDA_DELTA_BRIDGE_BF16="$l" \
   -DREPLAY_ENTRY="chunk_kda_c32_g3_${cfg}_$name" ${G3_EXTRA_FLAGS:-} \
   -c tests/compile/chunk_kda_c32_replay.cpp -o "$out/$cfg/$name.o" >"$out/$cfg/$name.log" 2>&1 &pids+=("$!")
 done
done
status=0;for pid in "${pids[@]}";do wait "$pid" || status=1;done
[[ $status == 0 ]] || { cat "$out"/*/*.log;exit 1; }
sha256sum "$out"/*/*.o >"$out/sha256.txt"
