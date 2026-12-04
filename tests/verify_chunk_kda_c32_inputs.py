"""Verify the replay harness input expressions equal the original fixed-case factory."""
import argparse,json,sys,hashlib
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('--reference-dir',type=Path,required=True);p.add_argument('--cases',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
sys.path.insert(0,str(a.reference_dir));from executor_chunk_kda_fwd import _prepare_inputs
source=next(x for x in json.loads(a.cases.read_text()) if x['id']==508)
rows=[]
for h,t,varlen in ((4,16384,False),(8,131072,True)):
 spec=json.loads(source['inputs'][2]['range_values']);spec.update(B=1,H=h,HV=h,T=t,K=128,V=128,
      chunk_size=32,layout='BSND',q_dtype='bf16',g_dtype='fp32',beta_dtype='fp32',seed=20261201,
      initial_state=False,output_final_state=False,state_v_first=False,explicit_chunk_indices=False,
      cu_seqlens=f'0,{t//8},{3*t//8},{t}' if varlen else None)
 torch.manual_seed(20261201);shape=(1,t,h,128)
 manual={}
 for name,shape_,scale,bias,dtype in [('q',shape,.05,0.,torch.bfloat16),('k',shape,.05,0.,torch.bfloat16),
      ('v',shape,.05,0.,torch.bfloat16),('g',shape,1.25,0.,torch.float32),('beta',(1,t,h),.35,1.5,torch.float32),
      ('A_log',(h,),.12,0.,torch.float32),('dt_bias',(h*128,),1.65,-3.,torch.float32)]:
  manual[name]=(torch.randn(shape_)*scale+bias).to(dtype)
 actual=_prepare_inputs(spec,torch.empty(1,dtype=torch.bfloat16),torch.empty(1,dtype=torch.float32),high_precision=False,seed=20261201)
 checks={name:torch.equal(value,getattr(actual,name)) for name,value in manual.items()};assert all(checks.values()),checks
 rows.append(dict(heads=h,tokens=t,varlen=varlen,fields=checks))
a.output.write_text(json.dumps(dict(reference_sha256=hashlib.sha256((a.reference_dir/'executor_chunk_kda_fwd.py').read_bytes()).hexdigest(),rows=rows),indent=2))
print(rows)
