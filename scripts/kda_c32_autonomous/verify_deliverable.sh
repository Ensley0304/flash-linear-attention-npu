#!/bin/bash
# One-command acceptance for the deepseek KDA C32 selection.
#
#   bash scripts/kda_c32_autonomous/verify_deliverable.sh [passes] [tag]
#
# Rebuilds the selected objects from this commit, runs the original CPU-FP64 +
# mixed gate on the shipped objects, then measures all eight cases with msprof
# Task Duration (warmup2/repeat5, three-term sum per call, median) and prints the
# standing table. Everything it writes goes to $KDA_BASE (default below).
set -u

PASSES=${1:-3}
TAG=${2:-verify}
BASE=${KDA_BASE:-/data/deepseek-kda-c32-20261205}
SRC="$BASE/source"
BUILD="$BASE/build/$TAG"
ACC="$BASE/accuracy/$TAG"
LOG="$BASE/logs/$TAG"
CASES="h4-t16384-dense h4-t16384-varlen h4-t131072-dense h4-t131072-varlen h8-t16384-dense h8-t16384-varlen h8-t131072-dense h8-t131072-varlen"

cd "$SRC" || { echo "no source at $SRC"; exit 1; }
git checkout -- . 2>/dev/null
git fetch -q origin deepseek/kda-c32-autonomous-a3
git checkout -q FETCH_HEAD
REV=$(git rev-parse HEAD)
echo "== commit $REV"
set +u; source /usr/local/Ascend/cann-9.3.0.P009/set_env.sh; set -u
mkdir -p "$ACC" "$LOG"

echo "== build"
rm -rf "$BUILD"
"$BASE/venv/bin/python" scripts/kda_c32_autonomous/build_selected.py \
  --output "$BUILD" --jobs 8 2>&1 | tail -1 || { echo "BUILD FAILED"; exit 1; }

echo "== precision gate on the shipped objects: original CPU FP64 + original mixed"
"$BASE/venv/bin/python" scripts/kda_c32_autonomous/validate.py \
  --build "$BUILD" --case all --output "$ACC/precision" \
  > "$LOG/precision.log" 2>&1
PREC=$?
/usr/bin/python3 - "$ACC/precision/summary.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    print("   cases %s  precision_pass %s  mixed_pass %s" % (
        d.get("cases"), d.get("precision_pass"), d.get("mixed_pass", "n/a")))
    for c in d.get("results", []):
        if not c.get("precision_pass"):
            print("   FAILED:", c.get("case"))
except FileNotFoundError:
    print("   NO SUMMARY (see the log)")
PY
echo "   runner exit: $PREC"

for pass in $(seq 1 "$PASSES"); do
  for CASE in $CASES; do
    OUT="$BASE/profile/$TAG-$pass-$CASE"; rm -rf "$OUT"
    msprof --task-time=l0 --output="$OUT" \
      --application="$BASE/venv/bin/python scripts/kda_c32_autonomous/validate.py \
        --build $BUILD --case $CASE --output $ACC/$pass-$CASE --c64 --skip-fp64" \
      > "$LOG/$pass-$CASE.log" 2>&1
    CSV=$(find "$OUT" -name "op_summary*.csv" | head -1)
    if [ -z "$CSV" ]; then echo "   NO_CSV $pass $CASE"; continue; fi
    "$BASE/venv/bin/python" scripts/kda_c32_autonomous/summarize_msprof.py \
      --csv "$CSV" --case "$CASE" --output "$ACC/$pass-$CASE.json" >/dev/null 2>&1
  done
  echo "== measured pass $pass"
done

/usr/bin/python3 - "$ACC" "$PASSES" $CASES <<'PY'
import json, os, statistics as st, sys
acc, passes, cases = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
print("\n%-22s %10s %10s %8s %7s %6s %10s" % (
    "case", "C32 med us", "C64 med us", "ratio", "spread%", "n", "needs<=1.5"))
ok5 = ok18 = 0
for c in cases:
    v = []
    for p in range(1, passes + 1):
        f = os.path.join(acc, "%d-%s.json" % (p, c))
        if os.path.exists(f):
            d = json.load(open(f))
            v.append((d["C32"]["median_us"], d["C64_complete"]["median_us"]))
    if not v:
        print("%-22s MISSING" % c); continue
    a = st.median([x for x, _ in v]); b = st.median([y for _, y in v])
    spread = 100.0 * (max(x for x, _ in v) - min(x for x, _ in v)) / a if len(v) > 1 else 0.0
    r = b / a
    ok5 += r >= 1.5; ok18 += r >= 1.8
    print("%-22s %10.1f %10.1f %8.3f %7.1f %6d %10.1f" % (c, a, b, r, spread, len(v), b / 1.5))
print("\n>=1.5x: %d/%d   >=1.8x: %d/%d" % (ok5, len(cases), ok18, len(cases)))
PY
