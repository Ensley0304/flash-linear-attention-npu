#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source CANN}"
mkdir -p gamma-probe;pids=()
for n in 64 128;do for e in false true;do for l in false true;do
 name=${n}_${e}_${l}
 bisheng -xcce -std=c++17 -O2 --cce-aicore-arch=dav-c220 --cce-aicore-only \
  -DENTRY=gamma_probe_$name -DPROBE_N=$n -DEARLY=$e -DDELTA_BF=$l \
  -I"$ASCEND_HOME_PATH/asc" -I"$ASCEND_HOME_PATH/asc/include" \
  -I"$ASCEND_HOME_PATH/asc/include/basic_api" \
  -I"$ASCEND_HOME_PATH/aarch64-linux/ascendc/include/highlevel_api" \
  -c tests/compile/chunk_kda_c32_gamma_probe.cpp -o gamma-probe/$name.o > gamma-probe/$name.log 2>&1 &pids+=("$!")
done;done;done
status=0;for pid in "${pids[@]}";do wait "$pid" || status=1;done
[[ $status == 0 ]] || exit 1
sha256sum gamma-probe/*.o > gamma-probe/sha256.txt
