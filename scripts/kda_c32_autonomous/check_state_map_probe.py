#!/usr/bin/env python3
"""Check new NPU F/B and state projection primitives, never FULL/performance."""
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
    p.add_argument('--jobs',type=int,default=20);p.add_argument('--card',type=int,default=7);p.add_argument('--chip',type=int,default=1)
    p.add_argument('--pattern',choices=('zero','random','basis'),default='random')
    p.add_argument('--dual',action='store_true');p.add_argument('--wait-idle-seconds',type=int,default=600)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    assert os.getenv('ASCEND_RT_VISIBLE_DEVICES')==str(2*a.card+a.chip),'selector/guard must name the same single chip'
    receipt=json.loads((a.build/'build.json').read_text());path=a.build/receipt['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['sha256']
    import torch
    import torch_npu
    torch.set_num_threads(1)
    context=torch.load(a.context,map_location='cpu',weights_only=False);h=context['case']['heads'];jobs=a.jobs
    assert jobs>0 and jobs%h==0
    factors=context['factors'].reshape(-1,29*1024)[:jobs].contiguous();assert len(factors)==jobs
    meta=factors[:,28672:29312].contiguous().view(torch.float32).reshape(jobs,160)
    m=factors[:,24576:26624].contiguous().view(torch.bfloat16).reshape(jobs,32,32)
    kp=factors[:,8192:16384].contiguous().view(torch.bfloat16).reshape(jobs,32,128)
    kr=factors[:,16384:24576].contiguous().view(torch.bfloat16).reshape(jobs,32,128)
    values=context['inputs'][2][:,:jobs//h*32].contiguous().reshape(jobs//h,32,h,128).permute(0,2,1,3).reshape(jobs,32,128)
    w=(m.float()@(meta[:,:32,None]*kp.float()).bfloat16().float()).bfloat16()
    ubf=(m.float()@(meta[:,:32,None]*values.float()).bfloat16().float()).bfloat16()
    operands=torch.cat([z.contiguous().view(torch.uint8).reshape(jobs,-1) for z in (w,ubf)],dim=1).contiguous()
    torch.manual_seed(20261206);state=(torch.randn(h,128,128)*.005).bfloat16()
    if a.pattern=='zero':state.zero_();state.view(torch.int16)[:,:,1::2]=-32768
    elif a.pattern=='basis':
        state.zero_()
        for head in range(h):
            for row in range(128):state[head,row,(row*17+head)%128]=(-1 if row%2 else 1)*.25
    # All CPU setup precedes the final occupancy check and NPU context creation.
    wait_begin=time.monotonic();last_foreign=None
    while True:
        check=subprocess.run(['npu-smi','info','-t','proc-mem','-i',str(a.card),'-c',str(a.chip)],capture_output=True,text=True,check=True)
        now=time.monotonic();occupied=bool(re.search(r'Process id:\s*\d+',check.stdout))
        if occupied:last_foreign=now
        if not occupied and (last_foreign is None or now-last_foreign>2):break
        if now-wait_begin>a.wait_idle_seconds:raise RuntimeError('bounded idle wait expired; no context opened')
        time.sleep(.5)
    torch.npu.set_device(0);assert torch.npu.get_device_name(0)=='Ascend910_9362'
    x=[z.npu() for z in (factors,operands,state)]
    products=torch.empty(jobs*128*1024,dtype=torch.uint8,device='npu')
    diagnostic=torch.empty(jobs*224*1024,dtype=torch.uint8,device='npu');workspace=torch.empty(1,dtype=torch.uint8,device='npu')
    config=torch.tensor([h,jobs,int(a.dual)],dtype=torch.uint64).view(torch.uint8).npu()
    lib=ct.CDLL(str(a.shim));lib.replay_load.argtypes=[ct.c_char_p,ct.c_char_p,ct.POINTER(ct.c_void_p),ct.POINTER(ct.c_void_p)]
    lib.replay_launch_sync.argtypes=[ct.c_void_p,ct.c_uint32,ct.c_void_p,ct.POINTER(ct.c_void_p)]
    acl=ct.CDLL('libascendcl.so');sync=ct.c_void_p();acl.aclrtGetHardwareSyncAddr.argtypes=[ct.POINTER(ct.c_void_p)]
    assert acl.aclrtGetHardwareSyncAddr(ct.byref(sync))==0
    binary,fn=ct.c_void_p(),ct.c_void_p();assert lib.replay_load(str(path).encode(),receipt['entry'].encode(),ct.byref(binary),ct.byref(fn))==0
    args=(ct.c_void_p*14)(*[z.data_ptr() for z in x],products.data_ptr(),diagnostic.data_ptr(),0,0,0,workspace.data_ptr(),0,0,config.data_ptr(),0,sync.value)
    snapshots=[]
    for poison in (0xa5,0x5a):
        products.fill_(poison);diagnostic.fill_(poison);torch.npu.synchronize()
        assert lib.replay_launch_sync(fn,20,torch.npu.current_stream().npu_stream,args)==0
        torch.npu.synchronize();snapshots.append((products.cpu(),diagnostic.cpu()))
    assert all(torch.equal(x,y) for x,y in zip(*snapshots)),'poison runs differ'
    prod,diag=[z.reshape(jobs,-1) for z in snapshots[-1]]
    def get(buf,at,dtype):
        size=4 if dtype==torch.float32 else 2
        return buf[:,at:at+16384*size].contiguous().view(dtype).reshape(jobs,128,128)
    ftemp=get(diag,0,torch.float32);fraw=get(diag,64*1024,torch.float32)
    hp=get(diag,128*1024,torch.float32);hn=get(diag,192*1024,torch.bfloat16)
    hi=get(prod,0,torch.bfloat16);lo=get(prod,32*1024,torch.bfloat16);bias=get(prod,64*1024,torch.float32)
    def eq(x,y):return torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    expected_f=torch.zeros_like(ftemp)-ftemp;index=torch.arange(128);expected_f[:,index,index]+=meta[:,32:]
    exact=dict(f_diag_sign=eq(fraw,expected_f),hi_rne=eq(hi,fraw.bfloat16()),
        lo_residual=eq(lo,(fraw-hi.float()).bfloat16()),state_rne=eq(hn,(hp+bias).bfloat16()))
    rows=[]
    def dot(name,actual,left,right):
        left=left.double();right=right.double();expected=left@right;k=left.shape[-1];u=2**-24
        bound=(k*u/(1-k*u))*(left.abs()@right.abs());delta=(actual.double()-expected).abs()
        passed=bool(torch.isfinite(actual).all()) and bool((delta<=bound+torch.finfo(torch.float32).tiny).all())
        rows.append(dict(name=name,k=k,pass_bound=passed,max_abs=float(delta.max()),max_bound=float(bound.max()),
            max_bound_ratio=float((delta/bound.clamp_min(1e-300)).max())))
        return passed
    passed=dot('KresT_W',ftemp,kr.transpose(1,2),w)
    passed=dot('KresT_Ubf',bias,kr.transpose(1,2),ubf) and passed
    hs=state.unsqueeze(0).expand(jobs//h,-1,-1,-1).reshape(jobs,128,128)
    if a.dual:passed=dot('Fdual_H',hp,torch.cat((hi,lo),dim=2),torch.cat((hs,hs),dim=1)) and passed
    else:passed=dot('Fbf_H',hp,hi,hs) and passed
    finite=all(bool(torch.isfinite(x).all()) for x in (ftemp,fraw,hp,hn,hi,lo,bias))
    passed=passed and finite and all(exact.values())
    report=dict(scope='component only; uploaded factors and CPU-derived BF16 W/U; no FULL or performance claim',
        jobs=jobs,pattern=a.pattern,dual=a.dual,loaded=receipt,poison_uint8_equal=True,finite=finite,
        exact_checks=exact,dot_bound_checks=rows,pass_component=passed,
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('jobs','pattern','dual','exact_checks','dot_bound_checks','pass_component')}),flush=True)
    if not passed:
        torch.save(dict(products=prod,diagnostic=diag,state=state,operands=operands),a.output/'mismatch.pt')
        raise SystemExit(1)


if __name__=='__main__':main()
