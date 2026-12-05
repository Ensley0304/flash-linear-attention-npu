#!/usr/bin/env python3
"""Build isolated real-factor state-map layout and arithmetic probe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from selected_contract import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);home=Path(os.environ["ASCEND_HOME_PATH"])
    source=ROOT/"tests/compile/chunk_kda_c32_state_map_probe.cpp";target=a.output/"state_map_probe.o"
    cmd=["bisheng","-xcce","-std=c++17","-O2","--cce-aicore-arch=dav-c220","--cce-aicore-only"]
    cmd += ["-I"+str(home/x) for x in ("asc","asc/include","asc/include/basic_api","aarch64-linux/ascendc/include/highlevel_api")]
    cmd += ["-c",str(source),"-o",str(target)]
    with (a.output/"build.log").open("w") as log:subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    sources=[source,Path(__file__).resolve()]+list((ROOT/"fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22").glob("*.h"))
    hashes={}
    for path in sources:
        name=path.relative_to(ROOT);dest=a.output/"sources"/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest);hashes[name.as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    receipt=dict(entry="chunk_kda_c32_state_map_probe",file=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        command=cmd,sources=hashes,head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip())
    (a.output/"build.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(dict(file=str(target),sha256=receipt["sha256"])))


if __name__=="__main__":main()
