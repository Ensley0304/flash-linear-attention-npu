"""Run the fixed C32 FP64 equation comparison one case at a time.

This is a numerical diagnostic, not an ATK accuracy verdict. The varlen
segments are [0, T/8, 3*T/8, T] for the same total T and head count.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, help="write the eight JSON results")
    args = parser.parse_args()
    case_script = Path(__file__).with_name("check_chunk_kda_fwd_c32_a3_fp64.py")
    results = []
    for varlen in (False, True):
        for heads in (4, 8):
            for tokens in (16384, 131072):
                command = [sys.executable, str(case_script), "--heads", str(heads),
                           "--tokens", str(tokens)]
                if varlen:
                    command.append("--varlen")
                print(f"running H={heads} T={tokens} varlen={varlen}", flush=True)
                completed = subprocess.run(command, env=os.environ.copy(), text=True,
                                           capture_output=True, check=False)
                if completed.returncode:
                    print(completed.stdout, file=sys.stderr)
                    print(completed.stderr, file=sys.stderr)
                    raise SystemExit(completed.returncode)
                rows = [json.loads(line) for line in completed.stdout.splitlines()
                        if line.startswith("{")]
                if len(rows) != 1:
                    raise RuntimeError(f"expected one result: {completed.stdout}")
                result = rows[0]
                result["varlen"] = varlen
                results.append(result)
                print(json.dumps(result, sort_keys=True), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")


if __name__ == "__main__":
    main()
