"""Profile the eight fixed C32 paths and their same-input full C64 calls.

Run under an activated A3 environment with ASCEND_RT_VISIBLE_DEVICES set.
Each msprof subprocess uses the same benchmark seed and reports every task.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
import re
import statistics
import subprocess
import sys
import time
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
    parser.add_argument("--include-stable", action="store_true",
                        help="profile C64, default RunFixed C32, and opt-in P/C C32")
    parser.add_argument("--routes", nargs="+", choices=("c64", "stable", "pc_before", "candidate"),
                        help="profile only these routes; useful for a separate fixed wheel")
    parser.add_argument("--pc-before-python", type=Path,
                        help="independent verified wheel interpreter for H4 dense A/B")
    parser.add_argument("--target-speedup", type=float, default=1.8)
    parser.add_argument("--device-card", type=int,
                        help="npu-smi card ID for exclusive-chip checks")
    parser.add_argument("--device-chip", type=int,
                        help="npu-smi chip ID for exclusive-chip checks")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeat < 1 or args.target_speedup <= 0:
        parser.error("warmup must be nonnegative; repeat and target-speedup positive")
    if (args.device_card is None) != (args.device_chip is None):
        parser.error("device-card and device-chip must be supplied together")
    if args.routes and "pc_before" in args.routes and args.pc_before_python is None:
        parser.error("pc_before route requires --pc-before-python")

    args.output.mkdir(parents=True, exist_ok=True)
    occupancy_log = args.output / "device_occupancy.jsonl"

    def check_device_idle(stage: str, own_pgid: int | None = None) -> None:
        if args.device_card is None:
            return
        # A departing msprof child may retain the device briefly. Only wait
        # for PIDs proven to share this invocation's process group; an
        # external or unidentifiable PID invalidates the affected row.
        for attempt in range(5):
            probe = subprocess.run(
                ["npu-smi", "info", "-t", "proc-mem", "-i", str(args.device_card),
                 "-c", str(args.device_chip)], capture_output=True, text=True,
                check=True)
            pids = [int(pid) for pid in re.findall(r"Process id:\s*(\d+)",
                                                   probe.stdout)]
            if not pids:
                with occupancy_log.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({
                        "time_utc": datetime.now(timezone.utc).isoformat(),
                        "stage": stage, "attempt": attempt,
                        "status": "idle", "processes": []}) + "\n")
                return
            observed = []
            for pid in pids:
                try:
                    pgid = os.getpgid(pid)
                    command = Path(f"/proc/{pid}/comm").read_text().strip()
                except (OSError, ProcessLookupError):
                    pgid, command = None, "unknown"
                observed.append({"pid": pid, "command": command,
                                 "same_profile_group": pgid == own_pgid
                                 if own_pgid is not None else False})
            with occupancy_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"time_utc": datetime.now(timezone.utc).isoformat(),
                                         "stage": stage, "attempt": attempt,
                                         "processes": observed}) + "\n")
            if not all(item["same_profile_group"] for item in observed):
                raise RuntimeError(f"{stage}: external or unknown NPU PID(s) "
                                   f"{pids}; discard this row")
            if attempt < 4:
                time.sleep(1)
        raise RuntimeError(f"{stage}: this profiler's process group still "
                           "occupies the chip; discard this row")

    bench = Path(__file__).with_name("bench_chunk_kda_fwd_c32_a3_v2.py")
    rows = []
    previous_pgid = None
    for varlen in ([False, True] if args.paths == "both" else [args.paths == "varlen"]):
        for heads in args.heads:
            for tokens in args.tokens:
                variants = (tuple((64 if route == "c64" else 32, route)
                                  for route in args.routes) if args.routes else
                            ((64, "c64"), (32, "stable"), (32, "candidate"))
                            if args.include_stable else ((64, "c64"), (32, "c32")))
                for chunk, route in variants:
                    if route == "pc_before" and (varlen or heads != 4):
                        continue  # The isolated V64 change touches only H4 dense.
                    name = f"h{heads}_t{tokens}_{'varlen' if varlen else 'dense'}_{route}"
                    case_dir = args.output / name
                    interpreter = (str(args.pc_before_python) if route == "pc_before"
                                   else sys.executable)
                    cmd = ["msprof", f"--output={case_dir}", "--task-time=l0",
                           "--ai-core=off", interpreter, str(bench),
                           "--heads", str(heads), "--tokens", str(tokens),
                           "--chunk-size", str(chunk), "--warmup", str(args.warmup),
                           "--repeat", str(args.repeat)]
                    if varlen:
                        cmd.append("--varlen")
                    check_device_idle(f"before {name}", previous_pgid)
                    print("profiling", name, flush=True)
                    env = os.environ.copy()
                    if (args.include_stable or args.routes) and chunk == 32:
                        env["KDA_A3_C32_PC_EXPERIMENT"] = "1" if route in (
                            "candidate", "pc_before") else "0"
                    with (args.output / f"{name}.log").open("w", encoding="utf-8") as log:
                        process = subprocess.Popen(
                            cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
                        returncode = process.wait()
                        if returncode:
                            raise subprocess.CalledProcessError(returncode, cmd)
                    previous_pgid = process.pid
                    check_device_idle(f"after {name}", previous_pgid)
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
                    if chunk == 32:
                        pc_route = route in ("candidate", "pc_before") or (
                            route == "c32" and
                            env.get("KDA_A3_C32_PC_EXPERIMENT") == "1")
                        two_producer = (pc_route and not varlen and heads == 4 and
                                        env.get("KDA_A3_C32_PC_TWO_PRODUCERS") == "1")
                        quartet = (pc_route and not varlen and heads == 4 and
                                   env.get("KDA_A3_C32_H4_QUARTET") == "1")
                        expected_blocks = (16 if heads == 4 else 20) if \
                            pc_route and varlen else (4 * heads if quartet
                            else 3 * heads if two_producer
                            else 2 * heads if pc_route
                            else (3 if varlen else 1) * heads)
                        block_nums = {int(row["Block Num"]) for row in tasks}
                        if block_nums != {expected_blocks}:
                            raise RuntimeError(f"{name}: blockNum={block_nums}, "
                                               f"expected {expected_blocks}")
                    if chunk == 64:
                        required = ("ChunkKdaFwdPrepare", "ChunkFwdH", "ChunkKdaFwdFinalize")
                        for i in range(0, len(tasks), 3):
                            names = tuple(row["Op Name"] for row in tasks[i:i + 3])
                            if any(needle not in actual for needle, actual in zip(required, names)):
                                raise RuntimeError(f"{name}: unexpected C64 call: {names}")
                    calls = [sum(float(row["Task Duration(us)"])
                                 for row in tasks[i:i + tasks_per_call])
                             for i in range(0, len(tasks), tasks_per_call)]
                    report = {"name": name, "route": route,
                              "heads": heads, "tokens": tokens,
                              "varlen": varlen, "chunk_size": chunk,
                              "launches_per_call": tasks_per_call,
                              "block_nums": sorted({int(row["Block Num"]) for row in tasks}),
                              "task_duration_us": calls[args.warmup:],
                              "median_task_duration_us": statistics.median(calls[args.warmup:]),
                              "csv": str(csv_files[0])}
                    rows.append(report)
                    (args.output / "summary.partial.json").write_text(
                        json.dumps({"cases": rows, "warmup": args.warmup,
                                    "repeat": args.repeat}, indent=2), encoding="utf-8")
                    print(json.dumps(report, sort_keys=True), flush=True)
    pairs = {}
    for row in rows:
        key = (row["heads"], row["tokens"], row["varlen"])
        pairs.setdefault(key, {})[row["route"]] = row["median_task_duration_us"]
    if args.include_stable or args.routes:
        comparisons = [{"heads": h, "tokens": t, "varlen": v,
                        "candidate_over_c64": timings["candidate"] / timings["c64"],
                        "stable_over_c64": timings["stable"] / timings["c64"],
                        "candidate_over_stable": timings["candidate"] / timings["stable"],
                        "candidate_over_pc_before":
                            timings["candidate"] / timings["pc_before"]
                            if "pc_before" in timings else None,
                        "target_met": timings["candidate"] <=
                                      timings["c64"] / args.target_speedup}
                       for (h, t, v), timings in pairs.items()
                       if {"candidate", "stable", "c64"} <= timings.keys()]
    else:
        comparisons = [{"heads": h, "tokens": t, "varlen": v,
                        "c32_over_c64": timings["c32"] / timings["c64"],
                        "target_met": timings["c32"] <=
                                      timings["c64"] / args.target_speedup}
                       for (h, t, v), timings in pairs.items()
                       if {"c32", "c64"} <= timings.keys()]
    (args.output / "summary.json").write_text(
        json.dumps({"cases": rows, "comparisons": comparisons,
                    "target_speedup": args.target_speedup,
                    "warmup": args.warmup, "repeat": args.repeat}, indent=2),
        encoding="utf-8")
    print(json.dumps({"comparisons": comparisons}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
