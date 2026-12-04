#!/usr/bin/env bash
# Recovery collection only: no build, profiling or kernel execution.
set -euo pipefail
root=/data/codex-kda-c32-replay-20261204
cd "$root"
mkdir -p recovery-evidence
{
  date -Is
  hostname
  whoami
  pwd
  pgrep -af 'check_chunk_kda_c32_replay|profile_chunk_kda_c32_replay' || true
  npu-smi info
} > recovery-evidence/server-and-processes.txt 2>&1
sha256sum source-v3.tar named-v3/replay-build/*.o \
  named-v3/replay-build/*.so > recovery-evidence/current-artifact-sha256.txt
if [[ -f named-v3/replay-build/sha256.txt ]]; then
  (cd named-v3 && sha256sum -c replay-build/sha256.txt) \
    > recovery-evidence/build-hash-check.txt 2>&1 || true
fi
# Preserve absent records as absent. Do not synthesize a successful last row.
find . -type f \( \
  -path './recovery-evidence/*' -o \
  -name 'source-v3.tar' -o \
  -path './named-v3/replay-build/*' -o \
  -name 'small*.json' -o -name 'small*.log' -o \
  -name 'dense-*.json' -o -name 'varlen-*.json' -o \
  -name 'profile-chip15.log' -o \
  -path './named-v3/profiles-chip15/*.json' -o \
  -path './named-v3/profiles-chip15/*.log' -o \
  -path './named-v3/profiles-chip15/*occupancy.txt' -o \
  -path './named-v3/profiles-chip15/*/op_summary_*.csv' \
  \) -print0 > recovery-evidence/files.list0
tar --null -T recovery-evidence/files.list0 -cf recovery-evidence.tar
sha256sum recovery-evidence.tar > recovery-evidence.tar.sha256
printf '%s\n' "$root/recovery-evidence.tar" "$root/recovery-evidence.tar.sha256"
