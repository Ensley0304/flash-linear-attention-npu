import argparse
import ctypes as c
import json
from pathlib import Path
import torch
import torch_npu

p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True)
p.add_argument('--shim',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--op',type=int);p.add_argument('--columns',type=int)
a=p.parse_args();torch.npu.set_device(0);torch.manual_seed(81)
lib=c.CDLL(str(a.shim));lib.replay_load.argtypes=[c.c_char_p,c.c_char_p,c.POINTER(c.c_void_p),c.POINTER(c.c_void_p)]
lib.replay_launch.argtypes=[c.c_void_p,c.c_uint32,c.c_void_p,c.POINTER(c.c_void_p)]
functions={};handles=[]
for kind in ('old','new'):
    for op in range(3):
        for n in (64,128):
            label=f'layout_{op}_{n}_{kind}'
            binary,fn=c.c_void_p(),c.c_void_p()
            assert lib.replay_load(str(a.directory/(label+'.o')).encode(),
                ('bulk_'+label).encode(),c.byref(binary),c.byref(fn))==0
            functions[op,n,kind]=fn;handles.append(binary)
stream=torch.npu.current_stream().npu_stream
# Keep arguments immutable and alive for the entire process; the fixed-shape
# device entries do not use the placeholder tiling allocation.
tilings={(op,n):torch.tensor([op,n],dtype=torch.uint64).view(torch.uint8).npu()
         for op in range(3) for n in (64,128)}
rows=[]
for op in range(3):
    if a.op is not None and op!=a.op:continue
    for n in (64,128):
        if a.columns is not None and n!=a.columns:continue
        ashape=(32,32 if op==1 else 128);bshape=(128 if op==0 else 32,n)
        for pattern in ('zero','basis','unique','random'):
            def make(shape):
                if pattern=='zero' or pattern=='basis':return torch.zeros(shape,dtype=torch.bfloat16)
                if pattern=='unique':
                    bits=(torch.arange(shape[0]*shape[1],dtype=torch.int32)+0x3000).to(torch.int16)
                    return bits.view(torch.bfloat16).reshape(shape)
                return (torch.randint(-16,17,shape).float()/32).to(torch.bfloat16)
            left,right=make(ashape),make(bshape)
            if pattern=='basis':
                if op==2:
                    coords=[(0,15),(15,16),(16,31),(31,127)]
                    for i,(token,key) in enumerate(coords):left[token,key]=i+1;right[token,(i*16-1)%n]=i+1
                else:
                    ks=[15,16,31,0 if op==1 else 127]
                    for i,(row,k) in enumerate(zip((0,15,16,31),ks)):left[row,k]=i+1;right[k,(i*16-1)%n]=i+1
            identity=torch.zeros((32,128),dtype=torch.bfloat16);identity[:,:32]=torch.eye(32,dtype=torch.bfloat16)
            inputs=[x.npu() for x in (left,right,identity)]
            tiling=tilings[op,n]
            actuals={}
            for kind in ('old','new'):
                print(f'START op={op} n={n} pattern={pattern} kind={kind}',flush=True)
                out=torch.full((128,n),-333.,dtype=torch.float32,device='npu')
                ptrs=[x.data_ptr() for x in inputs]+[out.data_ptr()]+[0]*7+[tiling.data_ptr(),0]
                argv=(c.c_void_p*13)(*ptrs)
                torch.npu.synchronize()
                assert lib.replay_launch(functions[op,n,kind],1,stream,argv)==0
                torch.npu.synchronize();actuals[kind]=out.cpu()
            if not torch.equal(actuals['old'],actuals['new']):
                different=actuals['old']!=actuals['new']
                print('DIFF',different.sum().item(),torch.nonzero(different)[:20].tolist(),
                    'old',actuals['old'][different][:20].tolist(),
                    'new',actuals['new'][different][:20].tolist(),flush=True)
                raise AssertionError((op,n,pattern,'L0 observable mismatch'))
            expected=left.float()@right.float() if op!=2 else left.float().T@right.float()
            if op==1:expected=expected.to(torch.bfloat16).float()
            actual=actuals['new'][:expected.shape[0]]
            torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-7)
            if op==0:assert torch.equal(actuals['new'][32:],torch.full((96,n),-333.)), 'GM canary'
            rows.append(dict(op=op,columns=n,pattern=pattern,bytewise=True,
                cpu_maxabs=float((actual-expected).abs().max()),nonfinite=int((~torch.isfinite(actual)).sum())))
a.output.write_text(json.dumps(rows,indent=2));print(json.dumps(rows),flush=True)
