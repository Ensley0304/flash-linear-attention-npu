"""One physical MIX, real two-AIV recurrence, supplied factors, no producer.

Synthetic prepared operands deliberately isolate the consumer/slot protocol.
This is not a FULL benchmark and does not claim real Prepare has been hidden.
Simulator path launches one selected HO binary, then no D2H/scalar checks.
"""
import argparse,ctypes as c,hashlib,json,os,struct
from pathlib import Path
import torch
import torch_npu  # noqa
p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True)
p.add_argument('--shim',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--steps',type=int,default=9);p.add_argument('--simulator',action='store_true')
p.add_argument('--policy',type=int,default=1,choices=(0,1,2));p.add_argument('--width',type=int,default=128,choices=(64,128))
a=p.parse_args();torch.set_num_threads(1);torch.npu.set_device(0)
lib=c.CDLL(str(a.shim));lib.replay_load.argtypes=[c.c_char_p,c.c_char_p,c.POINTER(c.c_void_p),c.POINTER(c.c_void_p)]
lib.replay_launch_sync.argtypes=[c.c_void_p,c.c_uint32,c.c_void_p,c.POINTER(c.c_void_p)]
acl=c.CDLL('libascendcl.so');sync=c.c_void_p();acl.aclrtGetHardwareSyncAddr.argtypes=[c.POINTER(c.c_void_p)]
assert acl.aclrtGetHardwareSyncAddr(c.byref(sync))==0
stream=torch.npu.current_stream().npu_stream;handles=[];rows=[]
bits=lambda x:struct.unpack('I',struct.pack('f',x))[0]
eq=lambda x,y:torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
for n in ([a.width] if a.simulator else (64,128)):
 for pattern in (['random'] if a.simulator else ('zero','signedzero','basis','unique','random')):
  torch.manual_seed(511)
  t=a.steps*32;quartet=n==64
  def rand(shape):
   if pattern=='zero':return torch.zeros(shape,dtype=torch.bfloat16)
   if pattern=='signedzero':
    x=torch.zeros(shape,dtype=torch.int16);x.reshape(-1)[::2]=-32768;return x.view(torch.bfloat16)
   if pattern=='basis':
    x=torch.zeros(shape,dtype=torch.bfloat16);x.reshape(-1)[::257]=.125;return x
   if pattern=='unique':return ((torch.arange(torch.tensor(shape).prod().item()).reshape(shape)%61-30).float()/2048).bfloat16()
   return (torch.randn(shape)*.025).bfloat16()
  factors=torch.zeros((a.steps,29*1024),dtype=torch.uint8)
  fields=[rand((a.steps,32,128)) for _ in range(3)]
  for i,x in enumerate(fields):factors[:,i*8*1024:(i+1)*8*1024]=x.view(torch.uint8).reshape(a.steps,-1)
  m=(torch.eye(32).repeat(a.steps,1,1)+torch.tril(rand((a.steps,32,32)).float(),-1)).bfloat16()
  amat=torch.tril(rand((a.steps,32,32))).bfloat16()
  factors[:,24*1024:26*1024]=m.view(torch.uint8).reshape(a.steps,-1)
  factors[:,26*1024:28*1024]=amat.view(torch.uint8).reshape(a.steps,-1)
  meta=torch.cat((torch.full((a.steps,32),.6),torch.full((a.steps,128),.98)),1)
  factors[:,28*1024:28*1024+640]=meta.view(torch.uint8)
  v=rand((1,t,1,128));initial=torch.zeros((1,1,128,128)) if quartet else rand((1,1,128,128)).float()
  words=[a.steps,bits(128**-.5)>>16,bits(-5.),1,t,int(not quartet),1,1,1,1,4 if quartet else 2,1,1,bits(1e-6),3|4|16|64|(128|4096 if quartet else 0)]
  words += [0,t]+[0]*1023
  workspace=torch.empty(4*181*1024+64*1024,dtype=torch.uint8,device='npu')
  output=torch.empty_like(v,device='npu');final=torch.empty_like(initial,device='npu')
  dummy=torch.zeros(32,dtype=torch.float32).npu()
  tensors=[dummy,dummy,v.npu(),dummy,dummy,dummy,dummy,initial.npu(),workspace,output,final,torch.tensor(words,dtype=torch.uint64).view(torch.uint8).npu(),factors.flatten().npu()]
  argv=(c.c_void_p*14)(*[x.data_ptr() for x in tensors],sync.value)
  outputs={};states={};loaded={}
  for policy in ([a.policy] if a.simulator else (0,1,2)):
   for mode in (['ho'] if a.simulator else ('ho','h')):
    key=f'p{policy}_{mode}';path=a.directory/(key+'.o');entry='chunk_kda_c32_g5_consumer_'+key
    binary,fn=c.c_void_p(),c.c_void_p();assert lib.replay_load(str(path).encode(),entry.encode(),c.byref(binary),c.byref(fn))==0;handles.append(binary)
    loaded[key]=dict(path=str(path),entry=entry,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    # Simulator must not execute unrelated torch Fill kernels before the
    # selected target. The real consumer initializes its own sync/state.
    if not a.simulator:
     workspace.fill_(0xa5);output.fill_(float('nan'));final.fill_(float('nan'))
    torch.npu.synchronize()
    assert lib.replay_launch_sync(fn,1,stream,argv)==0
    torch.npu.synchronize()
    if a.simulator:
     print('one physical MIX consumer finished; no D2H or post-launch checks',flush=True);raise SystemExit(0)
    actual=output.cpu()[...,:n].clone()
    ring=workspace.cpu();assert (ring[-4096:]==0xa5).all(),'workspace guard overwritten'
    if n==64:assert torch.isnan(output.cpu()[...,64:]).all(),'V64 wrote inactive output half'
    at=(a.steps-1)%4*180*1024+148*1024
    state=ring[at:at+128*n*2].view(torch.bfloat16).reshape(128,n).clone()
    assert torch.isfinite(state).all()
    if mode=='ho':
     assert torch.isfinite(actual).all();outputs[policy]=actual
     if policy:assert eq(actual,outputs[0]),(n,pattern,key,'output')
    if policy==0 and mode=='ho':reference=state
    assert eq(state,reference),(n,pattern,key,'state')
    states[key]=hashlib.sha256(memoryview(state.view(torch.uint8).numpy())).hexdigest()
  rows.append(dict(width=n,pattern=pattern,steps=a.steps,physical_MIX=1,dual_AIV_real=True,output_state_uint8=True,loaded=loaded,state_hashes=states))
a.output.write_text(json.dumps(dict(rows=rows,scope='real recursive consumer supplied factors; no producer/fusion performance',physical_selector=os.getenv('ASCEND_RT_VISIBLE_DEVICES')),indent=2))
print('recursive component',len(rows),'cases',len(rows)*6,'launches',flush=True)
