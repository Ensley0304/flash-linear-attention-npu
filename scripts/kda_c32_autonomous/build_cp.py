#!/usr/bin/env python3
"""Build opt-in full online BF16 double-summary CP; no public installation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
from selected_contract import ROOT, read_cases, build_options


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--case",default="h4-t16384-dense")
    p.add_argument("--trace",action="store_true",help="diagnostic phase endpoints; never accepted performance")
    p.add_argument("--prefetch",action="store_true",help="G5 independent next Kplus/Qplus/Kres L0 slots within each complete pass")
    a=p.parse_args()
    home=Path(os.environ["ASCEND_HOME_PATH"])
    a.output.mkdir(parents=True,exist_ok=True)
    cases={c["key"]:c for c in read_cases()["cases"] if a.case in ("all",c["id"])}
    if not cases: p.error("unknown case")
    if any(c["heads"]!=4 or c["varlen"] for c in cases.values()):p.error("CP prototype currently supports dense H4 only")
    rows=[]
    for key,case in cases.items():
        options=build_options(case)
        options.update(CP_ENTRY="chunk_kda_c32_cp_"+key,
            CP_D_BF16=options["KDA_D_BRIDGE_BF16"],
            CP_DELTA_BF16=options["KDA_DELTA_BRIDGE_BF16"],
            CP_EARLY_GAMMA=options["KDA_EARLY_GAMMA"])
        if a.prefetch:options.update(KDA_CP_PREFETCH=True,KDA_C32_NEXT_INPUT_POLICY=2,CP_ENTRY=options["CP_ENTRY"]+"_prefetch")
        if a.trace:options.update(KDA_CP_TRACE=1,CP_ENTRY=options["CP_ENTRY"]+"_trace")
        cmd=["bisheng","-xcce","-std=c++17","-O2","--cce-aicore-arch=dav-c220","--cce-aicore-only"]
        cmd += ["-I"+str(home/x) for x in ("asc","asc/include","asc/include/basic_api","aarch64-linux/ascendc/include/highlevel_api")]
        cmd += [f"-D{k}={str(v).lower() if isinstance(v,bool) else v}" for k,v in options.items()]
        target=a.output/(key+".o")
        cmd += ["-c","tests/compile/chunk_kda_c32_cp.cpp","-o",str(target)]
        with target.with_suffix(".log").open("w") as log:
            subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        rows.append(dict(key=key,entry=options["CP_ENTRY"],file=target.name,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),command=cmd))
    paths=list((ROOT/"fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22").glob("*.h"))
    paths += [ROOT/"tests/compile/chunk_kda_c32_cp.cpp",Path(__file__).resolve()]
    for source in paths:
        copy=a.output/"sources"/source.relative_to(ROOT)
        copy.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,copy)
    receipt=dict(objects=rows,family="cp_bf16_double_summary",math_changed=True,trace_enabled=a.trace,
        next_inputs_prefetch=a.prefetch,
        head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True),
        sources={x.relative_to(ROOT).as_posix():hashlib.sha256(x.read_bytes()).hexdigest() for x in paths})
    (a.output/"cp-build.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(dict(objects=len(rows),receipt=str(a.output/"cp-build.json"))))


if __name__=="__main__": main()
