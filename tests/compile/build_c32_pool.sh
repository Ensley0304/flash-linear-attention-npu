#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source CANN}"
out=${POOL_BUILD_DIR:-pool-build};mkdir -p "$out"
pids=()
for p in 8 12; do
 bisheng -xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 --cce-aicore-only \
  -DKDA_POOL_PRODUCERS="$p" -DPOOL_ENTRY="chunk_kda_c32_pool$p" \
  -I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include" \
  -I"$ASCEND_HOME_PATH/asc/include/basic_api" \
  -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api" \
  -c tests/compile/chunk_kda_c32_pool.cpp -o "$out/pool$p.o" \
  >"$out/pool$p.log" 2>&1 & pids+=("$!")
done
status=0;for pid in "${pids[@]}";do wait "$pid" || status=1;done
if [[ $status != 0 ]];then cat "$out"/*.log;exit 1;fi
sha256sum "$out"/*.o > "$out/sha256.txt"
