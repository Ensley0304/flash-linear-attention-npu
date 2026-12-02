"""Profile the eight fixed C32 paths and their same-input full C64 calls.

Run under an activated A3 environment with ASCEND_RT_VISIBLE_DEVICES set.
Each msprof subprocess uses the same benchmark seed and reports every task.
"""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--heads", type=int, nargs="*", choices=(4, 8), default=[4, 8])
    parser.add_argument("--tokens", type=int, nargs="*", choices=(16384, 131072),
                        default=[16384, 131072])
    parser.add_argument("--paths", choices=("both", "dense", "varlen"), default="both")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeat < 1:
        parser.error("warmup must be nonnegative and repeat positive")
    args.output.mkdir(parents=True, exist_ok=True)
    bench = Path(__file__).with_name("bench_chunk_kda_fwd_c32_a3_v2.py")
    rows = []
    for varlen in ([False, True] if args.paths == "both" else [args.paths == "varlen"]):
        for heads in args.heads:
            for tokens in args.tokens:
                for chunk in (64, 32):
                    name = f"h{heads}_t{tokens}_{'varlen' if varlen else 'dense'}_c{chunk}"
                    case_dir = args.output / name
                    cmd = ["msprof", f"--output={case_dir}", "--task-time=l0",
                           "--ai-core=off", sys.executable, str(bench),
                           "--heads", str(heads), "--tokens", str(tokens),
                           "--chunk-size", str(chunk), "--warmup", str(args.warmup),
                           "--repeat", str(args.repeat)]
                    if varlen:
                        cmd.append("--varlen")
                    print("profiling", name, flush=True)
                    with (args.output / f"{name}.log").open("w", encoding="utf-8") as log:
                        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
                    csv_files = list(case_dir.glob("PROF_*/mindstudio_profiler_output/op_summary_*.csv"))
                    if len(csv_files) != 1:
                        raise RuntimeError(f"{name}: expected one op_summary, found {csv_files}")
                    with csv_files[0].open(newline="") as handle:
                        tasks = list(csv.DictReader(handle))
                    expected_name = ("ChunkKdaFwdFused" if chunk == 32 else None)
                    if expected_name and any(expected_name not in row["Op Name"] for row in tasks):
                        raise RuntimeError(f"{name}: unexpected kernel set: {[r['Op Name'] for r in tasks]}")
                    tasks_per_call = 1 if chunk == 32 else 3
                    expected_count = (args.warmup + args.repeat) * tasks_per_call
                    if len(tasks) != expected_count:
                        raise RuntimeError(f"{name}: {len(tasks)} tasks, expected {expected_count}")
                    if chunk == 64:
                        required = ("ChunkKdaFwdPrepare", "ChunkFwdH", "ChunkKdaFwdFinalize")
                        for i in range(0, len(tasks), 3):
                            names = tuple(row["Op Name"] for row in tasks[i:i + 3])
                            if any(needle not in actual for needle, actual in zip(required, names)):
                                raise RuntimeError(f"{name}: unexpected C64 call: {names}")
                    calls = [sum(float(row["Task Duration(us)"])
                                 for row in tasks[i:i + tasks_per_call])
                             for i in range(0, len(tasks), tasks_per_call)]
                    report = {"name": name, "heads": heads, "tokens": tokens,
                              "varlen": varlen, "chunk_size": chunk,
                              "launches_per_call": tasks_per_call,
                              "task_duration_us": calls[args.warmup:],
                              "median_task_duration_us": statistics.median(calls[args.warmup:]),
                              "csv": str(csv_files[0])}
                    rows.append(report)
                    print(json.dumps(report, sort_keys=True), flush=True)
    pairs = {}
    for row in rows:
        key = (row["heads"], row["tokens"], row["varlen"])
        pairs.setdefault(key, {})[row["chunk_size"]] = row["median_task_duration_us"]
    comparisons = [{"heads": h, "tokens": t, "varlen": v,
                    "c32_over_c64": timings[32] / timings[64],
                    "target_met": timings[32] <= 0.5 * timings[64]}
                   for (h, t, v), timings in pairs.items() if 32 in timings and 64 in timings]
    (args.output / "summary.json").write_text(
        json.dumps({"cases": rows, "comparisons": comparisons}, indent=2), encoding="utf-8")
    print(json.dumps({"comparisons": comparisons}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
