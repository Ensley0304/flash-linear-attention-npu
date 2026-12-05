#!/usr/bin/env python3
"""Guard a single chip, collect one exact model case and require usable CSV data."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from selected_contract import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--baseline-build", type=Path)
    p.add_argument("--case", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--profile-dir", type=Path, required=True, help="may use tmpfs; archive it after collection")
    p.add_argument("--card", type=int, required=True)
    p.add_argument("--chip", type=int, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(ROOT / "tests"))
    from c32_profile_guard import collect, interference
    command = [sys.executable, str(Path(__file__).with_name("validate.py")), "--build", str(a.build),
               "--case", a.case, "--output", str(a.output), "--c64", "--skip-fp64"]
    if a.baseline_build:
        command += ["--baseline-build", str(a.baseline_build)]
    audit = collect(command, a.profile_dir, a.card, a.chip)
    csvs = list(a.profile_dir.rglob("op_summary_*.csv"))
    if len(csvs) != 1:
        raise RuntimeError(f"Expected one usable device CSV, found {len(csvs)}; profiler exit status alone is insufficient")
    receipt = json.loads((a.build / "selected-build.json").read_text())
    result = a.output / (a.case + ".json")
    data = json.loads(result.read_text())
    strangers = [x for x in audit if not x["own"]]
    if strangers:
        raise RuntimeError(f"Foreign/unknown PIDs in measurement window: {strangers}")
    command = [sys.executable, str(Path(__file__).with_name("summarize_msprof.py")), "--csv", str(csvs[0]),
               "--case", a.case, "--output", str(a.output / "task-summary.json")]
    if receipt.get("variant_tag"):
        command += ["--variant-tag", receipt["variant_tag"]]
    if a.baseline_build:
        command += ["--bracket-baseline"]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
