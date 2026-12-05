#!/usr/bin/env python3
"""Build online W/U P8/P12 FULL and the original P12 control, never installs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from selected_contract import ROOT,read_cases,build_options


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--baseline-build",type=Path,required=True)
    p.add_argument("--producers",type=int,choices=(8,12),default=12)
    p.add_argument("--control",action="store_true")
    p.add_argument("--gate-input-batch",action="store_true")
    p.add_argument("--aic-ready",action="store_true",help="release producer AIVs after beta inputs; AIC publishes true W/U completion")
    p.add_argument("--beta-batch",action="store_true",help="32-row W/U beta operand transfers, same elementwise arithmetic")
    p.add_argument("--score-order",type=int,choices=(0,1),help="independent P12 preparation scheduling experiment")
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    home=Path(os.environ["ASCEND_HOME_PATH"])
    case=next(c for c in read_cases()["cases"] if c["id"]=="h8-t16384-dense")
    tag=("p" if a.control else "wu_p")+str(a.producers)
    if a.gate_input_batch:tag += "_ginput"
    if a.score_order is not None:tag += "_o"+str(a.score_order)
    if a.aic_ready:
        if a.control:p.error("--aic-ready requires W/U")
        tag += "_async"
    if a.beta_batch:
        if a.control:p.error("--beta-batch requires W/U")
        tag += "_b32"
    entry=case["entry"][:-5]+"_"+tag+"_full"
    options=build_options(case)
    if a.gate_input_batch:options["KDA_C32_GATE_INPUT_BATCH"]=True
    if a.aic_ready:options["KDA_WU_AIC_READY"]=True
    if a.beta_batch:options["KDA_WU_BETA_BATCH"]=True
    if a.score_order is not None:options["KDA_C32_SCORE_ORDER"]=a.score_order
    options.update(POOL_ENTRY=entry,KDA_POOL_PRODUCERS=a.producers) if a.control else options.update(REPLAY_ENTRY=entry,WU_POOL_PRODUCERS=a.producers)
    source="tests/compile/chunk_kda_c32_pool.cpp" if a.control else "tests/compile/chunk_kda_c32_wu_pool.cpp"
    cmd=["bisheng","-xcce","-std=c++17","-O2","--cce-aicore-arch=dav-c220","--cce-aicore-only"]
    cmd += ["-I"+str(home/x) for x in ("asc","asc/include","asc/include/basic_api","aarch64-linux/ascendc/include/highlevel_api")]
    cmd += [f"-D{k}={str(v).lower() if isinstance(v,bool) else v}" for k,v in options.items()]
    cmd += ["-c",source,"-o",str(a.output/"full.o")]
    with (a.output/"build.log").open("w") as log:subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    shim=a.baseline_build/"libreplay_acl.so";shutil.copyfile(shim,a.output/shim.name)
    headers=ROOT/"fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22"
    sources=list(headers.glob("*.h"))+list(headers.glob("*.inc"))+[ROOT/source,Path(__file__).resolve()]
    hashes={}
    for path in sources:
        rel=path.relative_to(ROOT);dest=a.output/"sources"/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest);hashes[rel.as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    workspace=8*4*(181 if a.control else 205)*1024+128+(9*32+12*128)*40
    receipt=dict(schema=1,variant_tag=tag,family="prepare_pool" if a.control else "wu_pool",math_changed=not a.control,
        strategy=dict(score_order=options["KDA_C32_SCORE_ORDER"],gate_input_batch=a.gate_input_batch,
            aic_ready=a.aic_ready,beta_batch=a.beta_batch,qk_batch=options["KDA_C32_PREPARE_QK_BATCH"],factor_sub_batch=options["KDA_C32_FACTOR_SUB_BATCH"],
            d_bridge_dtype="bf16" if a.control else "fp32",state_dtype="bf16",delta_dtype="bf16"),
        blocks=20,workspace_bytes=workspace,producer_count=a.producers,actual_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        sources=hashes,objects=[dict(key=case["key"],mode="full",entry=entry,file="full.o",command=cmd,
            sha256=hashlib.sha256((a.output/"full.o").read_bytes()).hexdigest())],
        shim=dict(file=shim.name,sha256=hashlib.sha256(shim.read_bytes()).hexdigest()))
    (a.output/"selected-build.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(dict(entry=entry,workspace_bytes=workspace)))


if __name__=="__main__":main()
