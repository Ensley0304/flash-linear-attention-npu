#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source target CANN}"
out=${REPLAY_BUILD_DIR:-trace-build}
mkdir -p "$out"
pids=()
for spec in full:0 ho:2 h:3; do
  name=${spec%:*}; mode=${spec#*:}
  bisheng -xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 \
    --cce-aicore-only -DREPLAY_MODE="$mode" \
    -DREPLAY_ENTRY="chunk_kda_c32_replay_${name}${REPLAY_ENTRY_SUFFIX:-}" \
    -DKDA_REPLAY_SYNC_BASE="${REPLAY_SYNC_BASE:-0}" \
    -DKDA_C32_BULK_COPY="${REPLAY_BULK_COPY:-false}" \
    -DKDA_C32_SLOT_PIPELINE="${REPLAY_SLOT_PIPELINE:-false}" \
    -DKDA_REPLAY_SPARSE_TRACE ${REPLAY_EXTRA_FLAGS:-} \
    -I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include" \
    -I"$ASCEND_HOME_PATH/asc/include/basic_api" \
    -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api" \
    -c tests/compile/chunk_kda_c32_replay.cpp -o "$out/$name.o" \
    >"$out/build-$name.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
sha256sum "$out"/*.o > "$out/sha256.txt"
