#!/usr/bin/env python3
"""Bounded idle wait followed by focused W/U checks; never interrupts another job."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--base",type=Path,required=True)
    p.add_argument("--build",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--wait-seconds",type=int,default=600)
    p.add_argument("--skip-components",action="store_true",help="reuse already passed unchanged probe, run fresh FULL only")
    p.add_argument("--profile-only",action="store_true",help="paired FULL W/U versus P12, plus independent exact S0 candidate")
    p.add_argument("--profile-single",action="store_true",help="one fresh paired FULL capture only")
    p.add_argument("--reference-build",type=Path,help="additional unchanged-numerics gate: require uint8 equality to this private reference")
    a=p.parse_args()
    physical=int(os.environ["ASCEND_RT_VISIBLE_DEVICES"]);card,chip=divmod(physical,2)
    a.output.mkdir(parents=True,exist_ok=True);start=time.monotonic();announced=False
    def idle():
        result=subprocess.run(["npu-smi","info","-t","proc-mem","-i",str(card),"-c",str(chip)],capture_output=True,text=True,check=True)
        return not re.search(r"Process id:\s*\d+",result.stdout)
    while not idle():
        if not announced:print(f"WAIT occupied physical{physical}; no NPU context opened",flush=True);announced=True
        if time.monotonic()-start>=a.wait_seconds:raise SystemExit("idle wait expired; no restart or cleanup performed")
        time.sleep(10)
    print(f"IDLE physical{physical}; starting focused checks",flush=True)
    def run(name,arguments):
        # Every child has its own immediate preflight; a new foreign context aborts it.
        log=a.output/(name+".log")
        with log.open("w") as out:
            timeout=a.wait_seconds+90 if any(x.endswith("profile_one.py") for x in arguments) else 90
            r=subprocess.run([sys.executable,*arguments],stdout=out,stderr=subprocess.STDOUT,timeout=timeout)
        print(name,"exit",r.returncode,flush=True)
        if r.returncode:
            print("\n".join(log.read_text().splitlines()[-15:]),flush=True)
            raise SystemExit(r.returncode)
    prefix="scripts/kda_c32_autonomous/"
    if a.profile_single:
        run("profile",[prefix+"profile_one.py","--build",str(a.build),"--baseline-build",str(a.reference_build or a.base/"p12-control-v1"),
            "--case","h8-t16384-dense","--output",str(a.output/"profile"),
            "--profile-dir",str(Path("/tmp/codex-kda-c32-autonomous-a3-20261205")/a.output.name/"profile"),
            "--card",str(card),"--chip",str(chip),"--wait-idle-seconds",str(a.wait_seconds)])
        return
    if a.profile_only:
        run("p12-bytewise",[prefix+"validate.py","--build",str(a.base/"p12-control-v1"),"--baseline-build",str(a.base/"baseline-build"),
            "--case","h8-t16384-dense","--output",str(a.output/"p12-bytewise"),"--skip-fp64"])
        run("wu-v3-profile",[prefix+"profile_one.py","--build",str(a.build),"--baseline-build",str(a.base/"p12-control-v1"),
            "--case","h8-t16384-dense","--output",str(a.output/"wu-v3-profile"),
            "--profile-dir","/tmp/codex-kda-c32-autonomous-a3-20261205/wu-v3-profile","--card",str(card),"--chip",str(chip)])
        run("s0-accuracy",[prefix+"validate.py","--build",str(a.base/"ginput-selected-v1"),"--baseline-build",str(a.base/"baseline-build"),
            "--case","h8-t16384-dense","--output",str(a.output/"s0-accuracy")])
        run("s0-profile",[prefix+"profile_one.py","--build",str(a.base/"ginput-selected-v1"),"--baseline-build",str(a.base/"baseline-build"),
            "--case","h8-t16384-dense","--output",str(a.output/"s0-profile"),
            "--profile-dir","/tmp/codex-kda-c32-autonomous-a3-20261205/s0-profile","--card",str(card),"--chip",str(chip)])
        print("PROFILE ROUND DONE; inspect exact task/PID receipts",flush=True)
        return
    for pattern in (() if a.skip_components else ("zero","basis")):
        run(pattern,[prefix+"check_wu_probe.py","--build",str(a.base/"wu-probe-v1"),"--shim",str(a.base/"baseline-build/libreplay_acl.so"),
            "--context","/tmp/codex-kda-c32-autonomous-a3-20261205/real-context-short.pt","--output",str(a.output/pattern),
            "--jobs","640","--pattern",pattern,"--card",str(card),"--chip",str(chip)])
    for chunks,initial in ((1,False),(2,False),(3,True),(5,False),(9,True),(16,False),(21,False)):
        name=f"chunks{chunks}-init{int(initial)}"
        args=[prefix+"validate.py","--build",str(a.build),"--baseline-build",str(a.reference_build or a.base/"baseline-build"),
            "--case","h8-t16384-dense","--output",str(a.output/name),"--numerical-candidate",
            "--diagnostic-tokens",str(chunks*32),"--repeat","1","--warmup","0"]
        if initial:args += ["--diagnostic-initial"]
        if a.reference_build:args += ["--require-baseline-uint8"]
        run(name,args)
    args=[prefix+"validate.py","--build",str(a.build),"--baseline-build",str(a.reference_build or a.base/"baseline-build"),
        "--case","h8-t16384-dense","--output",str(a.output/"model-h8-short"),"--numerical-candidate"]
    if a.reference_build:args += ["--require-baseline-uint8"]
    run("model-h8-short",args)
    print("FOCUSED PRECISION DONE; no performance acceptance implied",flush=True)


if __name__=="__main__":main()
