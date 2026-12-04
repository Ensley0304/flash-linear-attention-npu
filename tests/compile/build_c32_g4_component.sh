#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source target CANN}"
root=${PREPARE_BATCH_BUILD_DIR:-prepare-batch};mkdir -p "$root"
incs=(-I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include" -I"$ASCEND_HOME_PATH/asc/include/basic_api" -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api")
flags=(-xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 --cce-aicore-only)
pids=()
for family in base ab;do
 ab=false;[[ $family == ab ]] && ab=true
 for order in 0 1 2;do
  cfg=$family$order;mkdir -p "$root/$cfg"
  bisheng "${flags[@]}" "${incs[@]}" -DKDA_C32_PREPARE_QK_BATCH="$ab" -DKDA_C32_FACTOR_SUB_BATCH="$ab" -DPROBE_ORDER="$order" -DPREPARE_PROBE_ENTRY="chunk_kda_c32_prepare_${cfg}_probe" -c tests/compile/chunk_kda_c32_g4_component.cpp -o "$root/$cfg/probe.o" >"$root/$cfg/build.log" 2>&1 &pids+=("$!")
 done
done
status=0;for pid in "${pids[@]}";do wait "$pid" || status=1;done
[[ $status == 0 ]] || { cat "$root"/*/*.log;exit 1; }
