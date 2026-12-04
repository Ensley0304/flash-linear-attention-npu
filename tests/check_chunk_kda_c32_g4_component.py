"""Real S0 UB layout/norm/factors gate, with a separate service diagnostic."""
import argparse
import ctypes as c
import hashlib
import json
import time
from pathlib import Path
import torch
import torch_npu

p=argparse.ArgumentParser()
p.add_argument('--directory',type=Path,required=True)
p.add_argument('--shim',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--service',action='store_true')
a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1);torch.manual_seed(20261204);torch.npu.set_device(0)
lib=c.CDLL(str(a.shim));lib.replay_load.argtypes=[c.c_char_p,c.c_char_p,c.POINTER(c.c_void_p),c.POINTER(c.c_void_p)]
lib.replay_launch_sync.argtypes=[c.c_void_p,c.c_uint32,c.c_void_p,c.POINTER(c.c_void_p)]
acl=c.CDLL('libascendcl.so');sync=c.c_void_p();acl.aclrtGetHardwareSyncAddr.argtypes=[c.POINTER(c.c_void_p)]
assert acl.aclrtGetHardwareSyncAddr(c.byref(sync))==0
loaded={};handles=[];functions={}
for config in ('base0','base1','base2','ab0','ab1','ab2'):
    for kind in ('probe',):
        path=a.directory/config/(kind+'.o');binary,fn=c.c_void_p(),c.c_void_p()
        entry=f'chunk_kda_c32_prepare_{config}_{kind}'
        assert lib.replay_load(str(path).encode(),entry.encode(),c.byref(binary),c.byref(fn))==0
        handles.append(binary);functions[config,kind]=fn
        loaded[config,kind]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),entry=entry)
rows=[]
cases=[(heads,steps,pattern) for heads in (4,8) for steps in (1,3) for pattern in ('zero','signedzero','basis','unique','random','extreme')]
if a.service:cases=[(8,8,'random')]
for heads,steps,pattern in cases:
    shape=(steps*32,heads,128)
    if pattern=='zero':q=torch.zeros(shape);k=q.clone()
    elif pattern=='signedzero':
        q=torch.zeros(shape);q.view(torch.int32).reshape(-1)[::2]=-2147483648
        k=torch.zeros(shape);k.view(torch.int32).reshape(-1)[1::2]=-2147483648
    elif pattern=='basis':
        q=torch.zeros(shape);k=q.clone()
        for token in range(steps*32):
            for head in range(heads):
                q[token,head,(token*17+head*63)%128]=(head+1)/4
                k[token,head,(token*31+head*64+127)%128]=-(head+2)/8
    elif pattern=='unique':
        bits=(torch.arange(steps*32*heads*128,dtype=torch.int32)%0x2800+0x2000).to(torch.int16)
        q=bits.view(torch.bfloat16).reshape(shape).float()
        k=-q.roll(17,0).roll(65,2)*.25
    elif pattern=='extreme':
        q=torch.randn(shape)*1e8;k=torch.randn(shape)*1e-8
    else:q=torch.randn(shape)*.05;k=torch.randn(shape)*.17-.02
    q=q.to(torch.bfloat16);k=k.to(torch.bfloat16)
    g=torch.randn(shape)*1.25;beta=torch.randn((steps*32,heads))*.35+1.5
    alog=torch.randn(heads)*.12;dt=torch.randn((heads,128))*1.65-3
    inputs=[x.npu() for x in (q,k,g,beta,alog,dt)]
    jobs=steps*heads
    records=torch.empty(jobs*180*1024,dtype=torch.uint8,device='npu')
    norms=torch.empty((jobs,2,2,16,128),dtype=torch.float32,device='npu')
    metadata=torch.empty((jobs,512),dtype=torch.float32,device='npu')
    tiling=torch.tensor([steps,heads],dtype=torch.uint64).view(torch.uint8).npu()
    argv=(c.c_void_p*14)(*[x.data_ptr() for x in inputs],records.data_ptr(),norms.data_ptr(),metadata.data_ptr(),
                            0,0,tiling.data_ptr(),0,sync.value)
    def run(config,kind):
        assert lib.replay_launch_sync(functions[config,kind],1,torch.npu.current_stream().npu_stream,argv)==0
        torch.npu.synchronize()
    snapshots={};wall={};windows=[]
    sequence=('base0','base1','base2','ab0','ab1','ab2')
    for config in sequence:
        records.fill_(0xa5);norms.fill_(-333);metadata.fill_(-333);torch.npu.synchronize()
        print('START',heads,steps,pattern,config,flush=True)
        if a.service:
            window_begin=time.monotonic()
            for _ in range(2):run(config,'service')
            key=config if config not in wall else config+'_again';wall[key]=[]
            for _ in range(5):
                start=time.perf_counter_ns();run(config,'service');wall[key].append((time.perf_counter_ns()-start)/1000)
            windows.append(dict(mode=key,begin_monotonic=window_begin,end_monotonic=time.monotonic()))
        else:run(config,'probe')
        assert bool((records.cpu().reshape(jobs,180*1024)[:,172*1024:176*1024]==0x5a).all()),(config,'cache boundary canary')
        snapshots[config]=(records.cpu().reshape(jobs,180*1024)[:,:52*1024].clone(),norms.cpu().clone(),metadata.cpu().clone())
        if config!='base0':
            for field,old,new in zip(('six_factors_MA','QK_norm','metadata'),snapshots['base0'],snapshots[config]):
                assert torch.equal(old.contiguous().view(torch.uint8),new.contiguous().view(torch.uint8)),(heads,steps,pattern,config,field,int((old!=new).sum()))
    norm_error={}
    norm_words=snapshots["base0"][1].contiguous().view(torch.int32)
    zero_bits={"negative":int((norm_words==-2147483648).sum()),"positive":int((norm_words==0).sum())}
    if pattern=="signedzero":assert zero_bits["negative"]>0 and zero_bits["positive"]>0,zero_bits
    if not a.service:
        observed=snapshots['base0'][1]
        for kind,raw in enumerate((q,k)):
            raw=raw.float().reshape(steps,32,heads,128).permute(0,2,1,3).reshape(jobs,32,128)
            cpu=raw/(raw.square().sum(-1,keepdim=True)+1e-6).sqrt()
            actual=torch.cat((observed[:,0,kind],observed[:,1,kind]),dim=1)
            maxabs=float((actual-cpu).abs().max());norm_error['q' if kind==0 else 'k']=maxabs
            assert torch.isfinite(actual).all() and maxabs<2e-6,(pattern,kind,maxabs)
    rows.append(dict(heads=heads,steps=steps,pattern=pattern,all_fields_bytewise=True,cpu_norm_maxabs=norm_error,norm_zero_bits=zero_bits,
                     wall_us=wall,timing_windows=windows,scope='real norm/cache/projection and synthetic nontrivial score exercising real S2 scratch; no S1/recurrence/credits'))
result=dict(device=torch.npu.get_device_name(0),loaded={str(k):v for k,v in loaded.items()},rows=rows)
a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
