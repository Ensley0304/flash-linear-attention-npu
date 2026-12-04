#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source CANN}"
out=${BRIDGE_BUILD_DIR:-bridge-build};mkdir -p "$out"
pids=()
for config in ${BRIDGE_CONFIGS:-base d g dg}; do
  d=false;g=false;l=false;suffix=bridge_$config
  case $config in base) suffix=slots;; d) d=true;; g) g=true;; dg) d=true;g=true;; l) l=true;; gl) g=true;l=true;; dl) d=true;l=true;; dgl) d=true;g=true;l=true;; *) exit 2;; esac
  mkdir -p "$out/$config"
  for spec in ${BRIDGE_MODES:-full:0 ho:2 h:3}; do
    name=${spec%:*};mode=${spec#*:}
    bisheng -xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 --cce-aicore-only \
      -DREPLAY_MODE="$mode" -DREPLAY_ENTRY="chunk_kda_c32_replay_${name}_$suffix" \
      -DKDA_REPLAY_SYNC_BASE=1 -DKDA_C32_BULK_COPY=true -DKDA_C32_SLOT_PIPELINE=true \
      -DKDA_D_BRIDGE_BF16="$d" -DKDA_EARLY_GAMMA="$g" -DKDA_DELTA_BRIDGE_BF16="$l" ${BRIDGE_EXTRA_FLAGS:-} \
      -I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include" \
      -I"$ASCEND_HOME_PATH/asc/include/basic_api" \
      -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api" \
      -c tests/compile/chunk_kda_c32_replay.cpp -o "$out/$config/$name.o" \
      >"$out/$config/$name.log" 2>&1 & pids+=("$!")
  done
done
status=0;for pid in "${pids[@]}";do wait "$pid" || status=1;done
[[ "$status" == 0 ]] || exit 1
sha256sum "$out"/*/*.o > "$out/sha256.txt"
