#!/usr/bin/env python3
"""Summarize one-case validate.py --c64 profiling (not an occupancy certificate)."""
import argparse
import csv
import json
from pathlib import Path
import statistics

from selected_contract import read_cases


def stats(values):
    return dict(samples_us=values, median_us=statistics.median(values), min_us=min(values), max_us=max(values))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True, help="one actual device's op_summary CSV, one model case only")
    p.add_argument("--case", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--variant-tag", default="")
    p.add_argument("--candidate-entry",help="exact private FULL symbol when it does not use the G5 naming convention")
    p.add_argument("--bracket-baseline", action="store_true")
    p.add_argument('--reverse-bracket',action='store_true',help='two candidate timing groups around one reference group')
    p.add_argument("--candidate-blocks", type=int, choices=(16,20))
    p.add_argument("--baseline-blocks", type=int, choices=(16,20))
    p.add_argument("--baseline-variant-tag",default="")
    p.add_argument("--baseline-entry",help="exact private A/B/A reference symbol")
    a = p.parse_args()
    if a.warmup < 0 or a.repeat < 1:
        p.error("invalid warmup/repeat")
    case = next(c for c in read_cases()["cases"] if c["id"] == a.case)
    with a.csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    entry = a.candidate_entry or case["entry"][:-5] + ("_" + a.variant_tag if a.variant_tag else "") + "_full"
    c32 = [r for r in rows if r["Op Name"] == entry]
    count = a.warmup + a.repeat
    assert not a.reverse_bracket or a.bracket_baseline,'reverse requires bracket baseline'
    assert len(c32) == 2 + (2 if a.reverse_bracket else 1)*count, ("expected two correctness launches plus timed sequence", len(c32))
    stages = ("ChunkKdaFwdPrepare", "ChunkFwdH", "ChunkKdaFwdFinalize")
    c64 = [r for r in rows if any(r["Op Name"].endswith("_" + s + "_" + s) for s in stages)]
    assert len(c64) == 3 * count, ("C64 must be complete P/H/F for every call", len(c64))
    assert all(r["Op Name"].endswith("_" + stages[i % 3] + "_" + stages[i % 3]) for i, r in enumerate(c64))
    mapping = {(r["Device_id"], r["Block Num"], r["Mix Block Num"]) for r in c32}
    assert len(mapping) == 1
    device, blocks, mix = next(iter(mapping))
    expected_blocks=a.candidate_blocks or (20 if case["heads"]==8 and case["varlen"] else 16)
    assert (blocks, mix) == (str(expected_blocks),str(2*expected_blocks))
    assert {r["Device_id"] for r in c64} == {device}
    c32_samples = [float(r["Task Duration(us)"]) for r in (c32[2+a.warmup:2+count] if a.reverse_bracket else c32[-a.repeat:])]
    # Sum corresponding P/H/F within each call BEFORE taking a median.
    c64_samples = [sum(float(c64[3 * i + j]["Task Duration(us)"]) for j in range(3)) for i in range(a.warmup, count)]
    assert all(v > 0 for v in c32_samples + c64_samples)
    out = dict(case=a.case, C32=stats(c32_samples), C64_complete=stats(c64_samples),
               C64_over_C32=statistics.median(c64_samples) / statistics.median(c32_samples), mapping=list(next(iter(mapping))),
               occupancy_verified=False, original_precision_verified=False, target_accepted=False,
               note="Statistics only. Check PID guards, loaded C64 identities, source/binary match, precision, and reverse A/B/A before accepting a target.")
    if a.bracket_baseline:
        baseline_entry=a.baseline_entry or case["entry"][:-5]+("_"+a.baseline_variant_tag if a.baseline_variant_tag else "")+"_full"
        assert entry!=baseline_entry, "bracket requires distinct entries"
        baseline = [r for r in rows if r["Op Name"] == baseline_entry]
        assert len(baseline) == 1 + (1 if a.reverse_bracket else 2)*count, ("one correctness plus bracket groups", len(baseline))
        baseline_blocks=a.baseline_blocks or (20 if case["heads"]==8 and case["varlen"] else 16)
        assert {(r["Device_id"], r["Block Num"], r["Mix Block Num"]) for r in baseline} == {(device,str(baseline_blocks),str(2*baseline_blocks))}
        first = [float(r["Task Duration(us)"]) for r in baseline[1+a.warmup:1+count]]
        last = [float(r["Task Duration(us)"]) for r in baseline[-a.repeat:]]
        if a.reverse_bracket:
            after=[float(r['Task Duration(us)']) for r in c32[-a.repeat:]]
            out.update(timing_order='candidate/reference/candidate',baseline_middle=stats(first),C32_after=stats(after),
                middle_over_candidate_before=statistics.median(first)/statistics.median(c32_samples),
                middle_over_candidate_after=statistics.median(first)/statistics.median(after),
                C64_over_C32_after=statistics.median(c64_samples)/statistics.median(after))
        else:
            out.update(baseline_before=stats(first), baseline_after=stats(last),
                       before_over_candidate=statistics.median(first) / statistics.median(c32_samples),
                       after_over_candidate=statistics.median(last) / statistics.median(c32_samples))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
