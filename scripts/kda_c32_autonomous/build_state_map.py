#!/usr/bin/env python3
"""Build opt-in complete online state-map FULL; no public installation."""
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
    p.add_argument("--trace",action="store_true",help="phase cycles only; no accepted performance")
    p.add_argument("--matrix-add",action="store_true",help="BF16 B added by identity MMAD, direct BF16 state FIX; new precision variant")
    p.add_argument("--rank-update",action="store_true",help="factorized state update with BF16 R and D; new precision variant")
    p.add_argument("--pool",action="store_true",help="complete four-slot P16/H4 or P12/H8 pipeline; requires rank-update")
    p.add_argument("--value-bands",type=int,choices=(1,2),default=1,help="independent value-column consumers per head in pool")
    a=p.parse_args()
    if a.matrix_add and a.rank_update:p.error('choose one state representation')
    if a.pool and (not a.rank_update or a.trace):p.error('pool requires rank-update and a trace-off build')
    if a.value_bands!=1 and not a.pool:p.error('value bands require pool')
    home=Path(os.environ["ASCEND_HOME_PATH"])
    a.output.mkdir(parents=True,exist_ok=True)
    cases={c["key"]:c for c in read_cases()["cases"] if a.case in ("all",c["id"]) and not c["varlen"]}
    if not cases: p.error("unknown case")
    if any(c["heads"] not in (4,8) for c in cases.values()):p.error("dense H4/H8 only")
    rows=[]
    for key,case in cases.items():
        options=build_options(case)
        options.update(MAP_FULL_ENTRY="chunk_kda_c32_state_map_"+key)
        if a.matrix_add:options.update(KDA_MAP_MATRIX_ADD=True,MAP_FULL_ENTRY=options['MAP_FULL_ENTRY']+'_madd')
        if a.rank_update:options.update(KDA_MAP_RANK_UPDATE=True,MAP_FULL_ENTRY=options['MAP_FULL_ENTRY']+'_rank')
        if a.pool:options.update(KDA_MAP_POOL=True,KDA_WU_BETA_BATCH=True,MAP_FULL_ENTRY=options['MAP_FULL_ENTRY']+'_pool')
        if a.value_bands!=1:options.update(KDA_MAP_VALUE_BANDS=a.value_bands,MAP_FULL_ENTRY=options['MAP_FULL_ENTRY']+f'_vb{a.value_bands}')
        if a.trace:options.update(KDA_MAP_TRACE=1,MAP_FULL_ENTRY=options["MAP_FULL_ENTRY"]+"_trace")
        cmd=["bisheng","-xcce","-std=c++17","-O2","--cce-aicore-arch=dav-c220","--cce-aicore-only"]
        cmd += ["-I"+str(home/x) for x in ("asc","asc/include","asc/include/basic_api","aarch64-linux/ascendc/include/highlevel_api")]
        cmd += [f"-D{k}={str(v).lower() if isinstance(v,bool) else v}" for k,v in options.items()]
        target=a.output/(key+".o")
        cmd += ["-c","tests/compile/chunk_kda_c32_state_map.cpp","-o",str(target)]
        with target.with_suffix(".log").open("w") as log:
            subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        rows.append(dict(key=key,entry=options["MAP_FULL_ENTRY"],file=target.name,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),command=cmd))
    paths=list((ROOT/"fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22").glob("*.h"))
    paths += [ROOT/"tests/compile/chunk_kda_c32_state_map.cpp",Path(__file__).resolve()]
    for source in paths:
        copy=a.output/"sources"/source.relative_to(ROOT)
        copy.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,copy)
    receipt=dict(objects=rows,family="state_map_pool" if a.pool else "state_map_global",math_changed=True,blocks=20,trace_enabled=a.trace,matrix_add=a.matrix_add,rank_update=a.rank_update,pool=a.pool,value_bands=a.value_bands,
        pool_layout=dict(slot_bytes=276*1024,head_bytes=4*277*1024,consumer_scratch_bytes=180*1024,flags_bytes_per_head=3648*a.value_bands,identity_bytes=32*1024),
        products_offset=None if a.pool else 18587008+(32768 if a.matrix_add or a.rank_update else 0),
        product_bytes=dict(bf16=(96 if a.rank_update else 88 if a.matrix_add else 120)*1024,dual=None if a.rank_update else (120 if a.matrix_add else 152)*1024),
        head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True),
        sources={x.relative_to(ROOT).as_posix():hashlib.sha256(x.read_bytes()).hexdigest() for x in paths})
    (a.output/"map-build.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(dict(objects=len(rows),receipt=str(a.output/"map-build.json"))))


if __name__=="__main__": main()
