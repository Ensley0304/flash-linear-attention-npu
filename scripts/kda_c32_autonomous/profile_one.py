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
    p.add_argument("--wait-idle-seconds",type=int,default=600)
    p.add_argument('--host-poison',action='store_true')
    a = p.parse_args()
    if a.profile_dir.exists() and any(a.profile_dir.rglob("op_summary_*.csv")):
        raise RuntimeError("use a fresh profile directory; measured evidence is immutable")
    receipt = json.loads((a.build / "selected-build.json").read_text())
    baseline_info=json.loads((a.baseline_build/"selected-build.json").read_text()) if a.baseline_build else {}
    sys.path.insert(0, str(ROOT / "tests"))
    from c32_profile_guard import collect, interference
    command = [sys.executable, str(Path(__file__).with_name("validate.py")), "--build", str(a.build),
               "--case", a.case, "--output", str(a.output), "--c64", "--skip-fp64"]
    command += ["--wait-idle-seconds",str(a.wait_idle_seconds)]
    if a.host_poison:command += ['--host-poison']
    if a.baseline_build:
        command += ["--baseline-build", str(a.baseline_build)]
    if receipt.get("math_changed") or baseline_info.get("math_changed"):
        command += ["--numerical-candidate"]
    audit = collect(command, a.profile_dir, a.card, a.chip)
    csvs = list(a.profile_dir.rglob("op_summary_*.csv"))
    if len(csvs) != 1:
        raise RuntimeError(f"Expected one usable device CSV, found {len(csvs)}; profiler exit status alone is insufficient")
    result = a.output / (a.case + ".json")
    data = json.loads(result.read_text())
    windows=data["measurement_windows"]
    strangers = interference(audit,windows)
    guard=dict(windows=windows,policy="c32_profile_guard.interference; two-second padding",
        foreign_observed_total=sum(not x["own"] for x in audit),foreign_in_padded_windows=strangers,
        no_foreign_observed_in_padded_windows=not bool(strangers))
    (a.output/"measurement-guard.json").write_text(json.dumps(guard,indent=2)+"\n")
    if strangers:
        raise RuntimeError(f"Foreign/unknown PIDs in measurement window: {strangers}")
    command = [sys.executable, str(Path(__file__).with_name("summarize_msprof.py")), "--csv", str(csvs[0]),
               "--case", a.case, "--output", str(a.output / "task-summary.json")]
    if receipt.get("variant_tag"):
        command += ["--variant-tag", receipt["variant_tag"]]
    if a.baseline_build:
        command += ["--bracket-baseline"]
        baseline_receipt=json.loads((a.baseline_build/"selected-build.json").read_text())
        if baseline_receipt.get("blocks"):
            command += ["--baseline-blocks",str(baseline_receipt["blocks"])]
        if baseline_receipt.get("variant_tag"):
            command += ["--baseline-variant-tag",baseline_receipt["variant_tag"]]
    if receipt.get("blocks"):
        command += ["--candidate-blocks",str(receipt["blocks"])]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
