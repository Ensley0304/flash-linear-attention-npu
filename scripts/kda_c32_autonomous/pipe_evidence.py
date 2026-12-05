#!/usr/bin/env python3
"""Extract hardware pipe busy/idle evidence for the C32 op from a PipeUtilization CSV."""
import csv
import sys


def num(row, key):
    try:
        return float(row.get(key, "") or 0.0)
    except ValueError:
        return 0.0


def main():
    path, entry = sys.argv[1], sys.argv[2]
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    hit = [r for r in rows if r["Op Name"] == entry][-5:]
    if not hit:
        print("op not found:", entry)
        return
    print("C32 op=%s  n=%d" % (entry, len(hit)))
    print("  Task Duration(us): %s" % ["%.1f" % num(r, "Task Duration(us)") for r in hit])
    for key in ("aicore_time(us)", "aic_mac_time(us)", "aic_mte1_time(us)",
                "aic_mte2_time(us)", "aic_fixpipe_time(us)", "aic_scalar_time(us)",
                "aic_icache_miss_rate", "aiv_time(us)", "aiv_vec_time(us)",
                "aiv_scalar_time(us)", "aiv_mte2_time(us)", "aiv_mte3_time(us)",
                "aiv_icache_miss_rate", "cube_utilization(%)"):
        vals = [num(r, key) for r in hit]
        if any(vals):
            print("    %-22s %s" % (key, ["%.3f" % v for v in vals]))
    task = num(hit[-1], "Task Duration(us)")
    aiv = num(hit[-1], "aiv_time(us)")
    aic = num(hit[-1], "aicore_time(us)")
    if task:
        print("    => AIC busy %.1f%%   AIV busy %.1f%% of Task Duration"
              % (100.0 * aic / task, 100.0 * aiv / task))


if __name__ == "__main__":
    main()
