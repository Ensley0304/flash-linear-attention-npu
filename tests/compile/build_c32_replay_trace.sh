#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source target CANN}"
mkdir -p trace-build
pids=()
for spec in full:0 ho:2 h:3; do
  name=${spec%:*}; mode=${spec#*:}
  bisheng -xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 \
    --cce-aicore-only -DREPLAY_MODE="$mode" -DREPLAY_ENTRY="chunk_kda_c32_replay_$name" \
    -DKDA_REPLAY_SPARSE_TRACE \
    -I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include" \
    -I"$ASCEND_HOME_PATH/asc/include/basic_api" \
    -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api" \
    -c tests/compile/chunk_kda_c32_replay.cpp -o "trace-build/$name.o" \
    >"trace-build/build-$name.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
sha256sum trace-build/*.o > trace-build/sha256.txt
