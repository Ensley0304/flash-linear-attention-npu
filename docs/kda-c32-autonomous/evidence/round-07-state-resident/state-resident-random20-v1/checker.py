#!/usr/bin/env python3
"""Strict component check of two on-chip state updates and immediate projection.

Fixture F/Kres/U/P is CPU-derived from real NPU factors, not a FULL forward.
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('build','shim','context','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--jobs',type=int,default=20);p.add_argument('--pattern',choices=('random','zero','basis'),default='random')
    p.add_argument('--card',type=int,default=7);p.add_argument('--chip',type=int,default=0)
    p.add_argument('--wait-idle-seconds',type=int,default=600);p.add_argument('--dump',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    checker=Path(__file__).read_bytes();(a.output/'checker.py').write_bytes(checker)
    assert os.getenv('ASCEND_RT_VISIBLE_DEVICES')==str(2*a.card+a.chip)
    receipt=json.loads((a.build/'build.json').read_text());path=a.build/receipt['file']
    assert receipt['entry']=='chunk_kda_c32_state_resident_probe'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['sha256']
    import torch
    import torch_npu
    torch.set_num_threads(1)
    d=torch.load(a.context,map_location='cpu',weights_only=False);jobs=a.jobs;h=d['case']['heads']
    assert jobs>0 and jobs%h==0 and 'factor_jobs' not in d,'use complete original real-factor context'
    f=d['factors'].reshape(-1,29*1024)[:jobs].contiguous();assert len(f)==jobs
    def mat(offset,r,c):return f[:,offset:offset+r*c*2].contiguous().view(torch.bfloat16).reshape(jobs,r,c)
    qp=mat(0,32,128);kp=mat(8192,32,128);kr=mat(16384,32,128);m=mat(24576,32,32)
    meta=f[:,28672:29312].contiguous().view(torch.float32).reshape(jobs,160)
    vv=d['inputs'][2][:,:jobs//h*32].contiguous().reshape(jobs//h,32,h,128).permute(0,2,1,3).reshape(jobs,32,128)
    w=(m.float()@(meta[:,:32,None]*kp.float()).bfloat16().float()).bfloat16()
    ub=(m.float()@(meta[:,:32,None]*vv.float()).bfloat16().float()).bfloat16()
    fm=(torch.diag_embed(meta[:,32:])-kr.transpose(1,2).float()@w.float()).bfloat16()
    torch.manual_seed(20261206);state=(torch.randn(jobs,128,128)*.005).bfloat16()
    if a.pattern=='zero':state.zero_();state.view(torch.int16)[:,:,1::2]=-32768;ub.zero_()
    if a.pattern=='basis':
        state.zero_();qp=torch.zeros_like(qp)
        for j in range(jobs):
            for row in range(128):state[j,row,(row*17+j)%128]=(-1 if row%2 else 1)*.25
            for row in range(32):qp[j,row,(j*32+row)%128]=1
    operands=torch.cat([x.contiguous().view(torch.uint8).reshape(jobs,-1) for x in (fm,state,kr,ub,qp)],dim=1)
    assert operands.shape==(jobs,88*1024)
    begin=time.monotonic();last_foreign=None
    while True:
        proc=subprocess.run(['npu-smi','info','-t','proc-mem','-i',str(a.card),'-c',str(a.chip)],capture_output=True,text=True,check=True)
        now=time.monotonic();occupied=bool(re.search(r'Process id:\s*\d+',proc.stdout))
        if occupied:last_foreign=now
        if not occupied and (last_foreign is None or now-last_foreign>2):break
        if now-begin>a.wait_idle_seconds:raise RuntimeError('bounded wait expired; no NPU context opened')
        time.sleep(.5)
    torch.npu.set_device(0);assert torch.npu.get_device_name(0)=='Ascend910_9362'
    inp=operands.npu();out=torch.empty(jobs*224*1024,dtype=torch.uint8,device='npu')
    cfg=torch.tensor([jobs],dtype=torch.uint64).view(torch.uint8).npu()
    lib=ct.CDLL(str(a.shim));lib.replay_load.argtypes=[ct.c_char_p,ct.c_char_p,ct.POINTER(ct.c_void_p),ct.POINTER(ct.c_void_p)]
    lib.replay_launch_sync.argtypes=[ct.c_void_p,ct.c_uint32,ct.c_void_p,ct.POINTER(ct.c_void_p)]
    acl=ct.CDLL('libascendcl.so');acl.aclrtSetOpExecuteTimeOutWithMs.argtypes=[ct.c_uint32]
    assert acl.aclrtSetOpExecuteTimeOutWithMs(30000)==0
    sync=ct.c_void_p();acl.aclrtGetHardwareSyncAddr.argtypes=[ct.POINTER(ct.c_void_p)]
    assert acl.aclrtGetHardwareSyncAddr(ct.byref(sync))==0
    binary,fn=ct.c_void_p(),ct.c_void_p();assert lib.replay_load(str(path).encode(),receipt['entry'].encode(),ct.byref(binary),ct.byref(fn))==0
    args=(ct.c_void_p*14)(inp.data_ptr(),out.data_ptr(),0,0,0,0,0,0,0,0,0,cfg.data_ptr(),0,sync.value)
    snapshots=[]
    for poison in (0xa5,0x5a):
        out.copy_(torch.full((out.numel(),),poison,dtype=torch.uint8));torch.npu.synchronize()
        assert lib.replay_launch_sync(fn,20,torch.npu.current_stream().npu_stream,args)==0
        torch.npu.synchronize();snapshots.append(out.cpu())
    poison_equal=torch.equal(*snapshots);raw=snapshots[-1].reshape(jobs,-1)
    rows=[];exact=[];old=state
    def dot(name,actual,left,right):
        left=left.double();right=right.double();expected=left@right;k=left.shape[-1];u=2**-24
        bound=(k*u/(1-k*u))*(left.abs()@right.abs());error=(actual.double()-expected).abs()
        passed=bool(torch.isfinite(actual).all()) and bool((error<=bound+torch.finfo(torch.float32).tiny).all())
        rows.append(dict(name=name,k=k,passed=passed,max_abs=float(error.max()),max_bound=float(bound.max()),max_bound_ratio=float((error/bound.clamp_min(1e-300)).max())))
    for step in range(2):
        base=step*112*1024
        hp=raw[:,base:base+64*1024].contiguous().view(torch.float32).reshape(jobs,128,128)
        hn=raw[:,base+64*1024:base+96*1024].contiguous().view(torch.bfloat16).reshape(jobs,128,128)
        projection=raw[:,base+96*1024:base+112*1024].contiguous().view(torch.float32).reshape(jobs,32,128)
        dot(f'state{step}_K160',hp,torch.cat((fm,kr.transpose(1,2)),dim=2),torch.cat((old,ub),dim=1))
        exact.append(torch.equal(hn.view(torch.uint8),hp.bfloat16().view(torch.uint8)))
        dot(f'projection{step}_reads_L1',projection,qp,hn)
        old=hn
    passed=poison_equal and all(exact) and all(r['passed'] for r in rows)
    report=dict(scope='component only; CPU-derived fixture; no FULL or performance claim',jobs=jobs,pattern=a.pattern,
        physical_chip=2*a.card+a.chip,loaded=receipt,poison_uint8_equal=poison_equal,state_rne=exact,
        fp64_dot_bounds=rows,pass_component=passed,checker_sha256=hashlib.sha256(checker).hexdigest(),
        operands_sha256=hashlib.sha256(operands.numpy().tobytes()).hexdigest(),output_sha256=hashlib.sha256(raw.numpy().tobytes()).hexdigest())
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('jobs','pattern','state_rne','fp64_dot_bounds','pass_component')}),flush=True)
    if a.dump or not passed:torch.save(dict(operands=operands,output=raw,report=report),a.output/'raw.pt')
    if not passed:raise SystemExit(1)


if __name__=='__main__':main()
