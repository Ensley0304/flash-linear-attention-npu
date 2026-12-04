#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source target CANN set_env.sh first}"
mkdir -p replay-build
for spec in full:0 capture:1 ho:2 h:3 prepare:4; do
  name=${spec%:*}; mode=${spec#*:}
  bisheng -xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 \
    --cce-aicore-only -DREPLAY_MODE="$mode" -DREPLAY_ENTRY="chunk_kda_c32_replay_$name" \
    -I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include" \
    -I"$ASCEND_HOME_PATH/asc/include/basic_api" \
    -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api" \
    -c tests/compile/chunk_kda_c32_replay.cpp -o "replay-build/$name.o" \
    >"replay-build/build-$name.log" 2>&1 &
done
wait
for name in full capture ho h prepare; do test -s "replay-build/$name.o"; done
g++ -std=c++17 -O2 -shared -fPIC tests/compile/c32_replay_acl.cpp \
  -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" \
  -lascendcl -o replay-build/libreplay_acl.so
sha256sum replay-build/*.o replay-build/*.so > replay-build/sha256.txt
