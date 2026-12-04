#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source target CANN}"
out=${G5_BUILD_DIR:-g5-build};mkdir -p "$out";pids=()
for spec in ${G5_CONFIGS:-gl_base_on_o0 g_ab_on_o1 dgl_ab_on_o1 old_base_off_o1 dgl_ab_off_o1 l_ab_on_o0 old_base_off_o0};do
 order=${spec##*_o};cfg=${spec%_o*};tag=${cfg##*_};plain=${cfg%_*};route=${plain%_*}
 ab=false;[[ $plain == *_ab ]] && ab=true;g3=false;[[ $tag == on ]] && g3=true
 d=false;g=false;l=false;bulk=true
 case "$route" in old)bulk=false;;g)g=true;;gl)g=true;l=true;;dgl)d=true;g=true;l=true;;l)l=true;;*)exit 2;;esac
 policy=${G5_POLICY:-1};slots=${G5_FORCE_SLOTS:-true};sbit=1;[[ $slots == false ]] && sbit=0
 key=${spec}_s${sbit}_p${policy};mkdir -p "$out/$key"
 for modeSpec in ${G5_MODES:-full:0 capture:1 ho:2 h:3 prepare:4};do
  name=${modeSpec%:*};mode=${modeSpec#*:}
  bisheng -xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 --cce-aicore-only \
   -I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include" -I"$ASCEND_HOME_PATH/asc/include/basic_api" \
   -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api" \
   -DKDA_C32_PREPARE_QK_BATCH="$ab" -DKDA_C32_FACTOR_SUB_BATCH="$ab" \
   -DKDA_C32_INDEPENDENT_Y_INPUTS="$g3" -DKDA_C32_SCORE_ORDER="$order" -DKDA_C32_NEXT_INPUT_POLICY="$policy" \
   -DREPLAY_MODE="$mode" -DKDA_REPLAY_SYNC_BASE=1 -DKDA_C32_BULK_COPY="$bulk" -DKDA_C32_SLOT_PIPELINE="$slots" \
   -DKDA_D_BRIDGE_BF16="$d" -DKDA_EARLY_GAMMA="$g" -DKDA_DELTA_BRIDGE_BF16="$l" \
   -DREPLAY_ENTRY="chunk_kda_c32_g5_${key}_$name" ${G5_EXTRA_FLAGS:-} \
   -c tests/compile/chunk_kda_c32_replay.cpp -o "$out/$key/$name.o" >"$out/$key/$name.log" 2>&1 &pids+=("$!")
 done
done
status=0;for pid in "${pids[@]}";do wait "$pid" || status=1;done
[[ $status == 0 ]] || { cat "$out"/*/*.log;exit 1; }
sha256sum "$out"/*/*.o >"$out/sha256.txt"
