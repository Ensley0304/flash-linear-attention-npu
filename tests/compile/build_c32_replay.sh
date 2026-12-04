#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source target CANN set_env.sh first}"
out=${REPLAY_BUILD_DIR:-replay-build}
mkdir -p "$out"
pids=()
for spec in full:0 capture:1 ho:2 h:3 prepare:4; do
  name=${spec%:*}; mode=${spec#*:}
  bisheng -xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 \
    --cce-aicore-only -DREPLAY_MODE="$mode" -DREPLAY_ENTRY="chunk_kda_c32_replay_$name" \
    -DKDA_REPLAY_SYNC_BASE="${REPLAY_SYNC_BASE:-0}" \
    -I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include" \
    -I"$ASCEND_HOME_PATH/asc/include/basic_api" \
    -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api" \
    -c tests/compile/chunk_kda_c32_replay.cpp -o "$out/$name.o" \
    >"$out/build-$name.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
for name in full capture ho h prepare; do test -s "$out/$name.o"; done
g++ -std=c++17 -O2 -shared -fPIC tests/compile/c32_replay_acl.cpp \
  -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" \
  -lascendcl -o "$out/libreplay_acl.so"
sha256sum "$out"/*.o "$out"/*.so > "$out/sha256.txt"
