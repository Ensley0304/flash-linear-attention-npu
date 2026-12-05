#!/usr/bin/env python3
"""Verify NPU W/U operands/products against exact FP64 dot-product error bounds.

This uploads prepared factors for component diagnosis. It is never a FULL timing.
"""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import re
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",type=Path,required=True);p.add_argument("--shim",type=Path,required=True)
    p.add_argument("--context",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=640);p.add_argument("--card",type=int,default=6);p.add_argument("--chip",type=int,default=0)
    p.add_argument("--pattern",choices=("zero","random","basis"),default="random")
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    pre=subprocess.run(["npu-smi","info","-t","proc-mem","-i",str(a.card),"-c",str(a.chip)],capture_output=True,text=True,check=True)
    assert not re.search(r"Process id:\s*\d+",pre.stdout),"chip occupied; context not opened"
    import torch
    import torch_npu
    torch.set_num_threads(1);torch.npu.set_device(0);assert torch.npu.get_device_name(0)=="Ascend910_9362"
    context=torch.load(a.context,map_location="cpu",weights_only=False);h=context["case"]["heads"]
    jobs=a.jobs;assert jobs>0 and jobs%h==0
    factors=context["factors"].reshape(-1,29*1024)[:jobs].contiguous();assert len(factors)==jobs
    values=context["inputs"][2][:,:jobs//h*32].contiguous()
    torch.manual_seed(20261206);state=(torch.randn(h,128,128)*.005).bfloat16()
    if a.pattern=="zero":
        state.zero_();state.view(torch.int16)[:,:,1::2]=-32768
    elif a.pattern=="basis":
        state.zero_()
        for head in range(h):
            for row in range(128):state[head,row,(row*17+head)%128]=(-1 if row%2 else 1)*.25
    x=[z.npu() for z in (factors,values,state)]
    products=torch.empty(jobs*24*1024,dtype=torch.uint8,device="npu")
    diagnostic=torch.empty(jobs*56*1024,dtype=torch.uint8,device="npu")
    workspace=torch.empty(20*180*1024,dtype=torch.uint8,device="npu")
    config=torch.tensor([h,jobs],dtype=torch.uint64).view(torch.uint8).npu()
    receipt=json.loads((a.build/"build.json").read_text());path=a.build/receipt["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt["sha256"]
    lib=ct.CDLL(str(a.shim));lib.replay_load.argtypes=[ct.c_char_p,ct.c_char_p,ct.POINTER(ct.c_void_p),ct.POINTER(ct.c_void_p)]
    lib.replay_launch_sync.argtypes=[ct.c_void_p,ct.c_uint32,ct.c_void_p,ct.POINTER(ct.c_void_p)]
    acl=ct.CDLL("libascendcl.so");sync=ct.c_void_p();acl.aclrtGetHardwareSyncAddr.argtypes=[ct.POINTER(ct.c_void_p)]
    assert acl.aclrtGetHardwareSyncAddr(ct.byref(sync))==0
    binary,fn=ct.c_void_p(),ct.c_void_p()
    assert lib.replay_load(str(path).encode(),receipt["entry"].encode(),ct.byref(binary),ct.byref(fn))==0
    args=(ct.c_void_p*14)(*[z.data_ptr() for z in x],products.data_ptr(),diagnostic.data_ptr(),0,0,0,
        workspace.data_ptr(),0,0,config.data_ptr(),0,sync.value)
    snapshots=[]
    for poison in (0xa5,0x5a):
        products.fill_(poison);diagnostic.fill_(poison);workspace.fill_(poison);torch.npu.synchronize()
        assert lib.replay_launch_sync(fn,20,torch.npu.current_stream().npu_stream,args)==0
        torch.npu.synchronize();snapshots.append((products.cpu(),diagnostic.cpu()))
    assert all(torch.equal(x,y) for x,y in zip(*snapshots)),"poisoned runs differ"
    prod,diag=snapshots[-1];prod=prod.reshape(jobs,-1);diag=diag.reshape(jobs,-1)
    def bf(buf,at,count):return buf[:,at:at+2*count].contiguous().view(torch.bfloat16).reshape(jobs,32,128)
    def fp(buf,at):return buf[:,at:at+16384].contiguous().view(torch.float32).reshape(jobs,32,128)
    def eq(x,y):return torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    wk=bf(diag,48*1024,4096);bv=bf(diag,40*1024,4096)
    kp=factors[:,8192:16384].contiguous().view(torch.bfloat16).reshape(jobs,32,128)
    meta=factors[:,28672:29312].contiguous().view(torch.float32).reshape(jobs,160)
    v=values.reshape(jobs//h,32,h,128).permute(0,2,1,3).reshape(jobs,32,128)
    assert eq(wk,(kp.float()*meta[:,:32,None]).bfloat16()),"betaK operands differ"
    assert eq(bv,(v.float()*meta[:,:32,None]).bfloat16()),"betaV operands differ"
    m=factors[:,24576:26624].contiguous().view(torch.bfloat16).reshape(jobs,32,32)
    w,u,d=fp(diag,0),fp(prod,8192),fp(diag,16384)
    wbf=bf(prod,0,4096);y=bf(diag,32768,4096)
    assert eq(wbf,w.bfloat16()),"W Fixpipe BF16 differs from FP32 RNE"
    assert eq(y,(u-d).bfloat16()),"Y correction differs"
    rows=[]
    def dot_check(name,actual,left,right):
        left=left.double();right=right.double();expected=left@right
        absolute=left.abs()@right.abs();k=left.shape[-1];u_round=2.**-24
        # Standard FP32 dot-product bound; exact BF16 products need no input rounding allowance.
        bound=(k*u_round/(1-k*u_round))*absolute
        delta=(actual.double()-expected).abs();finite=bool(torch.isfinite(actual).all())
        passed=finite and bool((delta<=bound+torch.finfo(torch.float32).tiny).all())
        rows.append(dict(name=name,pass_bound=passed,max_abs=float(delta.max()),max_bound=float(bound.max()),
            max_bound_ratio=float((delta/bound.clamp_min(1e-300)).max()),finite=finite))
        return passed
    u_pass=dot_check("U",u,m,bv);w_pass=dot_check("W",w,m,wk)
    passed=u_pass and w_pass
    hs=state.unsqueeze(0).expand(jobs//h,-1,-1,-1).reshape(jobs,128,128)
    passed=dot_check("W@H",d,wbf,hs) and passed
    report=dict(scope="component only; precomputed factors; no FULL or performance claim",pattern=a.pattern,jobs=jobs,
        loaded=receipt,poison_uint8_equal=True,beta_operands_uint8_equal=True,quantized_w_y_uint8_equal=True,
        fp32_error_bound_rows=rows,pass_component=passed)
    (a.output/"result.json").write_text(json.dumps(report,indent=2)+"\n")
    if not passed:torch.save(dict(products=prod,diagnostic=diag,state=state),a.output/"mismatch.pt")
    print(json.dumps({k:report[k] for k in ("pattern","jobs","fp32_error_bound_rows","pass_component")}),flush=True)
    if not passed:raise SystemExit(1)


if __name__=="__main__":main()
