"""Y/Delta/Gamma-state MIX component, not full KDA forward or its performance."""
import argparse,ctypes as c,json
from pathlib import Path
import torch,torch_npu
p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--shim',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=3)
p.add_argument('--only',help='e.g.128_true_false');p.add_argument('--simulator',action='store_true');a=p.parse_args()
torch.set_num_threads(1);torch.manual_seed(19);torch.npu.set_device(0)
lib=c.CDLL(str(a.shim));lib.replay_load.argtypes=[c.c_char_p,c.c_char_p,c.POINTER(c.c_void_p),c.POINTER(c.c_void_p)]
lib.replay_launch_sync.argtypes=[c.c_void_p,c.c_uint32,c.c_void_p,c.POINTER(c.c_void_p)]
acl=c.CDLL('libascendcl.so');sync=c.c_void_p();acl.aclrtGetHardwareSyncAddr.argtypes=[c.POINTER(c.c_void_p)]
assert acl.aclrtGetHardwareSyncAddr(c.byref(sync))==0
records=[];handles=[]
for n in (64,128):
 kr=(torch.randint(-8,9,(a.steps,32,128)).float()/32).to(torch.bfloat16)
 m=(torch.eye(32).expand(a.steps,32,32)+torch.randint(-2,3,(a.steps,32,32)).float()/64).to(torch.bfloat16)
 corr=(torch.randint(-8,9,(a.steps,32,n)).float()/32).to(torch.bfloat16)
 initial=(torch.randint(-8,9,(128,n)).float()/128).to(torch.bfloat16)
 gamma=torch.randint(24,33,(a.steps,128)).float()/32
 inputs=[x.npu() for x in (kr,m,corr,initial,gamma)]
 tiling=torch.tensor([a.steps],dtype=torch.uint64).view(torch.uint8).npu()
 snapshots={}
 for early in ('false','true'):
  for low in ('false','true'):
   label=f'{n}_{early}_{low}'
   if a.only and a.only!=label:continue
   binary,fn=c.c_void_p(),c.c_void_p()
   assert lib.replay_load(str(a.directory/(label+'.o')).encode(),('gamma_probe_'+label).encode(),c.byref(binary),c.byref(fn))==0
   handles.append(binary)
   d=torch.empty((a.steps,128,n),dtype=torch.bfloat16 if low=='true' else torch.float32,device='npu')
   state=torch.empty((a.steps,128,n),dtype=torch.bfloat16,device='npu')
   ptrs=[x.data_ptr() for x in inputs]+[d.data_ptr(),state.data_ptr(),0,0,0,tiling.data_ptr(),0,0,sync.value]
   argv=(c.c_void_p*14)(*ptrs)
   torch.npu.synchronize();assert lib.replay_launch_sync(fn,1,torch.npu.current_stream().npu_stream,argv)==0
   torch.npu.synchronize()
   if a.simulator:print('COMPONENT_LAUNCH_FINISHED',flush=True);continue
   actual=state.cpu();snapshots[early,low]=actual
   y=(m.float()@corr.float()).to(torch.bfloat16).float();delta=kr.float().transpose(1,2)@y
   if low=='true':delta=delta.to(torch.bfloat16).float()
   previous=initial;expected=[]
   for j in range(a.steps):
    previous=(gamma[j,:,None]*previous.float()+delta[j]).to(torch.bfloat16);expected.append(previous)
   torch.testing.assert_close(actual,torch.stack(expected),rtol=1e-5,atol=1e-7)
   if early=='true' and ('false',low) in snapshots:assert torch.equal(actual,snapshots['false',low])
   records.append(dict(columns=n,early=early,delta_bf16=low,steps=a.steps,cpu_checked=True))
a.output.write_text(json.dumps(records,indent=2));print(json.dumps(records),flush=True)
