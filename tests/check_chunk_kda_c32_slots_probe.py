"""Standalone D/E/Y/Delta/O slot/layout check; does not implement recurrence."""
import argparse
import ctypes as c
import json
import time
from pathlib import Path
import torch
import torch_npu
p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True)
p.add_argument('--shim',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--steps',type=int,default=9)
p.add_argument('--d-bf16',action='store_true')
p.add_argument('--delta-bf16',action='store_true')
p.add_argument('--timing-repeat',type=int,default=0);a=p.parse_args()
torch.set_num_threads(1)
torch.npu.set_device(0);torch.manual_seed(97)
lib=c.CDLL(str(a.shim));lib.replay_load.argtypes=[c.c_char_p,c.c_char_p,c.POINTER(c.c_void_p),c.POINTER(c.c_void_p)]
lib.replay_launch_sync.argtypes=[c.c_void_p,c.c_uint32,c.c_void_p,c.POINTER(c.c_void_p)]
acl=c.CDLL('libascendcl.so');sync=c.c_void_p();acl.aclrtGetHardwareSyncAddr.argtypes=[c.POINTER(c.c_void_p)]
assert acl.aclrtGetHardwareSyncAddr(c.byref(sync))==0
rows=[];handles=[]
for n in (64,128):
    for column in ('true','false'):
        for pattern in ('zero','basis','unique','random'):
            def rand(shape):
                if pattern=='zero':return torch.zeros(shape,dtype=torch.bfloat16)
                if pattern=='basis':
                    data=torch.zeros(shape,dtype=torch.bfloat16)
                    for j in range(a.steps):
                        for i in (0,15,16,31):data[j,i%shape[1],(i+j*17)%shape[2]]=j%3+1
                    return data
                if pattern=='unique':
                    bits=(torch.arange(shape[1]*shape[2],dtype=torch.int32)+0x3000).to(torch.int16)
                    matrix=bits.view(torch.bfloat16).reshape(shape[1:])
                    return torch.stack([matrix.roll(j,1) for j in range(shape[0])])
                return (torch.randint(-16,17,shape).float()/32).to(torch.bfloat16)
            kp,qp,state,kr,m,corr,amat=[rand((a.steps,*shape)) for shape in
                ((32,128),(32,128),(128,n),(32,128),(32,32),(32,n),(32,32))]
            cpu=[x.float() for x in (kp,qp,state,kr,m,corr,amat)]
            expected_d=cpu[0]@cpu[2]
            if a.d_bf16:expected_d=expected_d.to(torch.bfloat16)
            y=(cpu[4]@cpu[5]).to(torch.bfloat16).float()
            expected_delta=cpu[3].transpose(1,2)@y
            if a.delta_bf16:expected_delta=expected_delta.to(torch.bfloat16)
            expected_o=(cpu[1]@cpu[2]+cpu[6]@y).to(torch.bfloat16)
            inputs=[x.npu() for x in (kp,qp,state,kr,m,corr,amat)]
            tiling=torch.tensor([a.steps],dtype=torch.uint64).view(torch.uint8).npu()
            outputs={}
            wall={}
            for serial in ('true','false'):
                name=f'probe_{n}_{serial}_{column}'
                binary,fn=c.c_void_p(),c.c_void_p()
                assert lib.replay_load(str(a.directory/(name+'.o')).encode(),('slots_'+name).encode(),
                    c.byref(binary),c.byref(fn))==0
                handles.append(binary)
                d=torch.full((a.steps,32,n),-333.,dtype=torch.bfloat16 if a.d_bf16 else torch.float32,device='npu')
                delta=torch.full((a.steps,128,n),-333.,dtype=torch.bfloat16 if a.delta_bf16 else torch.float32,device='npu')
                out=torch.full((a.steps,32,n),-333.,dtype=torch.bfloat16,device='npu')
                receipt=torch.zeros(32,dtype=torch.int32,device='npu')
                ptrs=[x.data_ptr() for x in inputs]+[d.data_ptr(),delta.data_ptr(),out.data_ptr(),
                    receipt.data_ptr(),tiling.data_ptr(),0,sync.value]
                argv=(c.c_void_p*14)(*ptrs)
                torch.npu.synchronize();print('START',name,pattern,flush=True)
                assert lib.replay_launch_sync(fn,1,torch.npu.current_stream().npu_stream,argv)==0
                torch.npu.synchronize();outputs[serial]=[x.cpu() for x in (d,delta,out)]
                if a.timing_repeat:
                    for _ in range(2):
                        assert lib.replay_launch_sync(fn,1,torch.npu.current_stream().npu_stream,argv)==0
                        torch.npu.synchronize()
                    wall[serial]=[]
                    for _ in range(a.timing_repeat):
                        begin=time.perf_counter_ns()
                        assert lib.replay_launch_sync(fn,1,torch.npu.current_stream().npu_stream,argv)==0
                        torch.npu.synchronize();wall[serial].append((time.perf_counter_ns()-begin)/1000)
                    assert all(torch.equal(old,new.cpu()) for old,new in zip(outputs[serial],(d,delta,out)))
            for old,new,expected in zip(outputs['true'],outputs['false'],(expected_d,expected_delta,expected_o)):
                assert torch.equal(old,new),(n,column,pattern,'serial/async mismatch')
                torch.testing.assert_close(new,expected,rtol=1e-5,atol=1e-7)
            rows.append(dict(columns=n,column_band=column,pattern=pattern,steps=a.steps,bytewise=True,
                diagnostic_wall_us=wall))
a.output.write_text(json.dumps(rows,indent=2));print(json.dumps(rows),flush=True)
