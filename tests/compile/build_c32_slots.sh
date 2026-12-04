#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source CANN}"
out=${SLOTS_BUILD_DIR:-slots-build}
mkdir -p "$out"
includes=(-I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include"
  -I"$ASCEND_HOME_PATH/asc/include/basic_api"
  -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api")
flags=(-xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 --cce-aicore-only)
pids=()
for n in 64 128; do
  for serial in false true; do
    for column in true false; do
      name=probe_${n}_${serial}_${column}
      bisheng "${flags[@]}" "${includes[@]}" -DPROBE_N="$n" -DSLOT_PROBE_SERIAL="$serial" \
        -DPROBE_COLUMN_BAND="$column" -DENTRY="slots_$name" ${SLOTS_PROBE_FLAGS:-} \
        -c tests/compile/chunk_kda_c32_slots_probe.cpp -o "$out/$name.o" \
        >"$out/$name.log" 2>&1 & pids+=("$!")
    done
  done
done
for spec in ${SLOTS_MODES:-h:3}; do
  name=${spec%:*};mode=${spec#*:}
  bisheng "${flags[@]}" "${includes[@]}" -DREPLAY_MODE="$mode" -DKDA_C32_SLOT_PIPELINE=true \
    -DKDA_C32_BULK_COPY=true -DKDA_REPLAY_SYNC_BASE=1 \
    -DREPLAY_ENTRY="chunk_kda_c32_replay_${name}_slots" \
    -c tests/compile/chunk_kda_c32_replay.cpp -o "$out/$name.o" \
    >"$out/$name.log" 2>&1 & pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
sha256sum "$out"/*.o > "$out/sha256.txt"
