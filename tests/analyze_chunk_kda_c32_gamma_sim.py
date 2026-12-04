"""Model-clock overlap in the completed Y/Delta/Gamma component, not full KDA."""
import json,sys,re
from pathlib import Path
root=Path(sys.argv[1]);rows=[]
def read(name):return [x for x in json.loads((root/name/'trace.json').read_text())['traceEvents'] if x.get('ph')=='X']
cube=read('core0.cubecore0');mm=sorted([x for x in cube if x['name']=='MMAD'],key=lambda x:x['ts'])
fix=[x for x in cube if x['name']=='FIX_L0C_TO_DST'];assert len(mm)==6
for lane in (0,1):
 v=read('core0.veccore'+str(lane));prep_cast=sorted([x for x in v if x['name']=='VCONV' and 'Conv_type:BF16_F32' in x['args']['detail']],key=lambda x:x['ts']);broadcast=sorted([x for x in v if x['name']=='VBRCB'],key=lambda x:x['ts']);assert len(prep_cast)==3 and len(broadcast)==3
 mul=sorted([x for x in v if x['name']=='VMUL'],key=lambda x:x['ts']);assert len(mul)==6
 def bounds(e):return e['ts'],e['ts']+e['dur']
 def overlap(a,b):return max(0,min(a[1],b[1])-max(a[0],b[0]))
 for j in range(3):
  pair=mul[2*j:2*j+2];span=(min(x['ts'] for x in pair),max(x['ts']+x['dur'] for x in pair))
  assert pair[1]['ts']<=pair[0]['ts']+pair[0]['dur']
  delta=mm[2*j+1]
  df=[x for x in fix if 'Dst:OUT' in x['args']['detail'] and
      x['ts']>=delta['ts'] and (j==2 or x['ts']<mm[2*j+2]['ts'])]
  assert len(df)==1,(j,len(df))
  prep=(min(span[0],prep_cast[j]['ts'],broadcast[j]['ts']),span[1])
  rows.append(dict(scaled_prepare_model_interval_us=prep,overlap_prepare_Y_M_us=overlap(prep,bounds(mm[2*j])),lane=lane,chunk=j,scaled_mul_model_interval_us=span,Delta_mmad_interval_us=bounds(delta),
                   Delta_fix_interval_us=bounds(df[0]),overlap_Delta_M_us=overlap(span,bounds(delta)),
                   overlap_Delta_FIX_us=overlap(span,bounds(df[0])),pcs=[x['args']['pc_addr'] for x in pair]))
out=dict(scope='completed component Y/Delta/Gamma-state simulator, common simulator model time, not physical cross-core clocks',
         warning='instruction intervals not busy or full-operator benefit; two Mul intervals are unioned, not summed',rows=rows)
Path(sys.argv[2]).write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8',newline='\n')
for x in rows:print(x['lane'],x['chunk'],x['overlap_Delta_M_us'],x['overlap_Delta_FIX_us'])
