#!/usr/bin/env bash
cd /home/chenlinxin/codex-kda-c32-pool-lag-20261204
source /usr/local/Ascend/cann-9.2.0/set_env.sh
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=7 KDA_REPLAY_PROGRESS=1 KDA_HARNESS_STACK=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/cache" TORCH_EXTENSIONS_DIR="$PWD/extensions"
py=/home/chenlinxin/codex-kda-c32-a3-pipeline-a16/venv/bin/python
common=(--old old --bulk bulk --slots bridges/base --bridges bridges --candidate fixed8 --allow-a2-pool --card 7 --chip 0)
"$py" tests/profile_chunk_kda_c32_output_lag.py "${common[@]}" --output fixed8-short-a2 --worker --short >fixed8-short-a2.log 2>&1
"$py" tests/profile_chunk_kda_c32_output_lag.py "${common[@]}" --output fixed8-full-a2 >fixed8-full-a2.log 2>&1
"$py" tests/profile_chunk_kda_c32_output_lag.py "${common[@]}" --output fixed8-reverse-a2 --reverse >fixed8-reverse-a2.log 2>&1
