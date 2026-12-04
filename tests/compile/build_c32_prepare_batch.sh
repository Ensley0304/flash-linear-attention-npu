#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source target CANN}"
root=${PREPARE_BATCH_BUILD_DIR:-prepare-batch};mkdir -p "$root"
incs=(-I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include" -I"$ASCEND_HOME_PATH/asc/include/basic_api" -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api")
flags=(-xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 --cce-aicore-only)
pids=()
for cfg in ${PREPARE_BATCH_CONFIGS:-old a b ab};do
 a=false;b=false
 case "$cfg" in old);;a)a=true;;b)b=true;;ab)a=true;b=true;;*)exit 2;;esac
 mkdir -p "$root/$cfg"
 for dump in true false;do
  suffix=probe;[[ "$dump" == false ]] && suffix=service
  bisheng "${flags[@]}" "${incs[@]}" -DKDA_C32_PREPARE_QK_BATCH="$a" -DKDA_C32_FACTOR_SUB_BATCH="$b" \
   -DPREPARE_PROBE_DUMP="$dump" -DPREPARE_PROBE_ENTRY="chunk_kda_c32_prepare_${cfg}_$suffix" \
   -c tests/compile/chunk_kda_c32_prepare_batch_probe.cpp -o "$root/$cfg/$suffix.o" >"$root/$cfg/$suffix.log" 2>&1 & pids+=("$!")
 done
 for spec in ${PREPARE_BATCH_FIXED_SPECS:-full:0:false lag:0:true ho:2:false h:3:false lag_ho:2:true lag_h:3:true};do
  IFS=: read -r name mode lag <<< "$spec"
  bisheng "${flags[@]}" "${incs[@]}" -DKDA_C32_PREPARE_QK_BATCH="$a" -DKDA_C32_FACTOR_SUB_BATCH="$b" \
   -DFIXED_MODE="$mode" -DFIXED_LAG="$lag" -DFIXED_ENTRY="chunk_kda_c32_fixed8_$name" \
   ${PREPARE_BATCH_EXTRA_FLAGS:-} -c tests/compile/chunk_kda_c32_fixed8_lag.cpp -o "$root/$cfg/fixed8_$name.o" >"$root/$cfg/$name.log" 2>&1 & pids+=("$!")
 done
done
status=0;for pid in "${pids[@]}";do wait "$pid" || status=1;done
if [[ $status != 0 ]];then cat "$root"/*/*.log;exit 1;fi
sha256sum "$root"/*/*.o > "$root/sha256.txt"
