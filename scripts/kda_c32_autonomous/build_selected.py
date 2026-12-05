#!/usr/bin/env python3
"""Rebuild selected G5 strategies; never installs or changes public routing."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from selected_contract import ROOT, build_options, read_cases


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    """Best-effort identity. Plain source trees (no .git) fall back to KDA_SOURCE_REV."""
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except Exception:
        return os.environ.get("KDA_SOURCE_REV", "unknown")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--modes", nargs="+", choices=("full", "capture", "ho", "h", "prepare"), default=["full"])
    p.add_argument("--keys", nargs="+", default=None,
                   help="restrict to these unique config keys (default: all)")
    p.add_argument("--extra-defines", nargs="*", default=[],
                   help="extra -DNAME[=VALUE] entries for diagnostic builds only")
    p.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                   help="override one computed build option, e.g. KDA_D_BRIDGE_BF16=true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.jobs < 1:
        p.error("--jobs must be positive")
    home = os.getenv("ASCEND_HOME_PATH")
    if not home and not a.dry_run:
        p.error("source the target CANN set_env.sh; ASCEND_HOME_PATH is missing")
    home = Path(home or "/CANN_PLACEHOLDER")
    if not a.dry_run and not shutil.which("bisheng"):
        p.error("bisheng is not in PATH after CANN activation")
    output = a.output.resolve()
    include = ["-I" + str(home / suffix) for suffix in
               ("asc", "asc/include", "asc/include/basic_api", "aarch64-linux/ascendc/include/highlevel_api")]
    specs = {c["key"]: c for c in read_cases()["cases"]}
    overrides = {}
    for item in a.set:
        name, sep, value = item.partition("=")
        if not sep:
            p.error(f"--set needs NAME=VALUE, got {item!r}")
        overrides[name] = value
    if a.keys:
        unknown = [k for k in a.keys if k not in specs]
        if unknown:
            p.error(f"unknown --keys: {unknown}")
        specs = {k: specs[k] for k in a.keys}
    tasks = []
    for key, case in specs.items():
        for mode in a.modes:
            destination = output / key / (mode + ".o")
            entry = f"chunk_kda_c32_g5_{key}_{mode}"
            defines = dict(build_options(case), REPLAY_MODE=("full", "capture", "ho", "h", "prepare").index(mode), REPLAY_ENTRY=entry)
            for name, value in overrides.items():
                if name not in defines:
                    raise SystemExit(f"--set {name}: not a computed option")
                defines[name] = value
            command = ["bisheng", "-xcce", "-std=c++17", "-O2", "--cce-aicore-arch=dav-c220", "--cce-aicore-only"] + include
            command += [f"-D{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in defines.items()]
            command += [f"-D{d}" for d in a.extra_defines]
            command += ["-c", "tests/compile/chunk_kda_c32_replay.cpp", "-o", str(destination)]
            tasks.append(dict(key=key, mode=mode, entry=entry, file=destination.relative_to(output).as_posix(), command=command))
    host = ["g++", "-std=c++17", "-O2", "-shared", "-fPIC", "tests/compile/c32_replay_acl.cpp",
            "-I" + str(home / "include"), "-L" + str(home / "lib64"), "-lascendcl", "-o", str(output / "libreplay_acl.so")]
    if a.dry_run:
        print(json.dumps(dict(root=str(ROOT), tasks=tasks, host_command=host), ensure_ascii=False, indent=2))
        return
    output.mkdir(parents=True, exist_ok=True)

    def compile_one(task):
        target = output / task["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.with_suffix(".log").open("w", encoding="utf-8") as log:
            result = subprocess.run(task["command"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"compile failed: {target.with_suffix('.log')}")
        return dict(task, sha256=sha(target))

    with ThreadPoolExecutor(max_workers=a.jobs) as executor:
        rows = list(executor.map(compile_one, tasks))
    subprocess.run(host, cwd=ROOT, check=True)
    headers = ROOT / "fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22"
    paths = sorted(headers.glob("*.h")) + [ROOT / "tests/compile/chunk_kda_c32_replay.cpp", ROOT / "tests/compile/c32_replay_acl.cpp"]
    receipt = dict(schema=1, baseline="f04af582e3dbf3c8b7f70ff913a67990cf4817f2",
                   actual_head=git("rev-parse", "HEAD"),
                   git_status=git("status", "--short"),
                   sources={x.relative_to(ROOT).as_posix(): sha(x) for x in paths}, objects=rows,
                   shim=dict(file="libreplay_acl.so", sha256=sha(output / "libreplay_acl.so"), command=host),
                   note="Fresh source build; equality to historical loaded binaries is NOT assumed.")
    (output / "selected-build.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(manifest=str(output / "selected-build.json"), objects=len(rows))))


if __name__ == "__main__":
    main()
