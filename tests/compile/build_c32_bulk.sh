#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source CANN}"
mkdir -p bulk-build
sync=${REPLAY_SYNC_BASE:-0}
includes=(-I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include"
  -I"$ASCEND_HOME_PATH/asc/include/basic_api"
  -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api")
flags=(-xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 --cce-aicore-only)
pids=()
for kind in old new; do
  value=false; if [[ "$kind" == new ]]; then value=true; fi
  for op in 0 1 2; do
    for n in 64 128; do
      label="layout_${op}_${n}_${kind}"
      bisheng "${flags[@]}" "${includes[@]}" -DBULK="$value" -DPROBE_N="$n" -DPROBE_OP="$op" \
        -DENTRY="bulk_$label" -c tests/compile/chunk_kda_c32_bulk_layout.cpp \
        -o "bulk-build/$label.o" >"bulk-build/$label.log" 2>&1 &
      pids+=("$!")
    done
  done
done
bisheng "${flags[@]}" "${includes[@]}" -DKDA_C32_BULK_COPY=true -DREPLAY_MODE=3 \
  -DKDA_REPLAY_SYNC_BASE="$sync" \
  -DREPLAY_ENTRY=chunk_kda_c32_replay_h_bulk -c tests/compile/chunk_kda_c32_replay.cpp \
  -o bulk-build/h.o >bulk-build/h.log 2>&1 &
pids+=("$!")
if [[ "${BULK_FULL:-0}" == 1 ]]; then
  for spec in full:0 ho:2; do
    name=${spec%:*}; mode=${spec#*:}
    bisheng "${flags[@]}" "${includes[@]}" -DKDA_C32_BULK_COPY=true \
      -DREPLAY_MODE="$mode" -DKDA_REPLAY_SYNC_BASE="$sync" \
      -DREPLAY_ENTRY="chunk_kda_c32_replay_${name}_bulk" \
      -c tests/compile/chunk_kda_c32_replay.cpp -o "bulk-build/$name.o" \
      >"bulk-build/$name.log" 2>&1 &
    pids+=("$!")
  done
fi
for pid in "${pids[@]}"; do wait "$pid"; done
sha256sum bulk-build/*.o >bulk-build/sha256.txt
