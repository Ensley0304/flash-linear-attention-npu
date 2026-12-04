#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source CANN}"
out=${FIXED_BUILD_DIR:-fixed8};mkdir -p "$out";pids=()
for spec in ${FIXED_SPECS:-full:0:false lag:0:true ho:2:false h:3:false lag_ho:2:true lag_h:3:true};do
 IFS=: read -r name mode lag <<< "$spec"
 bisheng -xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 --cce-aicore-only \
  -DFIXED_MODE="$mode" -DFIXED_LAG="$lag" -DFIXED_ENTRY="chunk_kda_c32_fixed8_$name" ${FIXED_EXTRA_FLAGS:-} \
  -I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include" -I"$ASCEND_HOME_PATH/asc/include/basic_api" \
  -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api" \
  -c tests/compile/chunk_kda_c32_fixed8_lag.cpp -o "$out/fixed8_$name.o" >"$out/$name.log" 2>&1 & pids+=("$!")
done
status=0;for pid in "${pids[@]}";do wait "$pid" || status=1;done
if [[ $status != 0 ]];then cat "$out"/*.log;exit 1;fi
sha256sum "$out"/*.o > "$out/sha256.txt"
