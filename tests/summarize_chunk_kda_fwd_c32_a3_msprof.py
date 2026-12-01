"""Summarize the last three complete C64 calls in fixed-case msprof output."""

import argparse
import csv
import glob
import json
import statistics
from pathlib import Path


def summarize(root: Path, heads: int, tokens: int, chunk_size: int) -> dict:
    if chunk_size != 64:
        raise ValueError("C32 kernel grouping must be verified before aggregation")
    matches = glob.glob(str(root / f"msprof_h{heads}_t{tokens}_c{chunk_size}" / "**" / "op_summary_*.csv"), recursive=True)
    if len(matches) != 1:
        raise ValueError(f"expected one op_summary for H{heads} T{tokens} C{chunk_size}, got {matches}")
    with open(matches[0], newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    # Benchmark runs two warmups and three measured calls. C64 has three
    # kernels/call. C32 may need adapter kernels and must be grouped separately.
    kernels = 3
    if len(rows) != 5 * kernels:
        raise ValueError(f"expected {5 * kernels} task rows, got {len(rows)}")
    calls = [rows[i:i + kernels] for i in range(0, len(rows), kernels)]
    expected = ("ChunkKdaFwdPrepare", "ChunkFwdH", "ChunkKdaFwdFinalize")
    for call in calls:
        if any(name not in row["Op Name"] for name, row in zip(expected, call)):
            raise ValueError(f"unexpected kernel sequence: {[r['Op Name'] for r in call]}")
    durations = [[float(row["Task Duration(us)"]) for row in call] for call in calls[2:]]
    per_kernel = [statistics.median(call[i] for call in durations) for i in range(kernels)]
    totals = [sum(call) for call in durations]
    return {
        "heads": heads,
        "tokens": tokens,
        "chunk_size": chunk_size,
        "kernel_median_us": [round(value, 3) for value in per_kernel],
        "full_call_samples_us": [round(value, 3) for value in totals],
        "full_call_median_us": round(statistics.median(totals), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--chunk-size", type=int, choices=(64,), default=64)
    args = parser.parse_args()
    result = [summarize(args.root, h, t, args.chunk_size)
              for h in (4, 8) for t in (16384, 131072)]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
