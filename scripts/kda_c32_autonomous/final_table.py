#!/usr/bin/env python3
"""Median-of-passes eight-case table with spread, from summarize_msprof JSONs."""
import glob
import json
import os
import statistics as st

B = "/data/deepseek-kda-c32-20261205/accuracy"
order = ["h4-t16384-dense", "h4-t16384-varlen", "h4-t131072-dense", "h4-t131072-varlen",
         "h8-t16384-dense", "h8-t16384-varlen", "h8-t131072-dense", "h8-t131072-varlen"]
rows = {}
for prefix in ("sel4-", "fin-a-", "fin-b-"):
    for c in order:
        p = os.path.join(B, prefix + c + ".json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        rows.setdefault(c, []).append((d["C32"]["median_us"], d["C64_complete"]["median_us"]))
print("%-22s %9s %9s %7s %7s | %9s %7s" % (
    "case", "C32med", "C64med", "x", "spread%", "1.8needs", "1.5needs"))
ok5 = ok18 = 0
for c in order:
    v = rows.get(c, [])
    if not v:
        print("%-22s MISSING" % c)
        continue
    c32 = [a for a, _ in v]
    c64 = [b for _, b in v]
    m32 = st.median(c32)
    m64 = st.median(c64)
    spread = 100.0 * (max(c32) - min(c32)) / m32
    r = m64 / m32
    ok5 += r >= 1.5
    ok18 += r >= 1.8
    print("%-22s %9.1f %9.1f %7.3f %7.1f | %9.1f %7.1f" % (
        c, m32, m64, r, spread, m64 / 1.8, m64 / 1.5))
print("\npasses per case: %d ;  >=1.5x: %d/8 ;  >=1.8x: %d/8" % (
    len(rows.get(order[0], [])), ok5, ok18))
