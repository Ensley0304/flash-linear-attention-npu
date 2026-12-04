"""G4 local phase completion observations, never a cross-core busy timeline."""
import argparse,json,struct,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
p.add_argument('--version',choices=('v2','v3','v4','v5'),default='v3');a=p.parse_args();reports=[]
for path in sorted(a.root.rglob('h*.json')):
 if not (f'natural-long-{a.version}' in str(path) or 'control-natural-short-v2' in str(path) or 'control-natural-short-v3' in str(path)):continue
 r=json.loads(path.read_text())
 if r.get('g4_trace_schema')!=1:continue
 assert r['g4_output_state_bytewise'] and r['g4_full_stream_bytewise'] and r['g4_trace_ring_suffix_bytewise']
 blob=path.with_suffix('.g4_full.operand.bin').read_bytes();assert len(blob)==r['g4_trace_bytes']
 rows=[]
 for i in range(len(blob)//1024):
  w=[struct.unpack_from('<I',blob,i*1024+j//8*128+j%8*4)[0] for j in range(64)]
  if not w[0]:continue
  assert w[0]==0x47345350
  c=i//9;sample=i%9;lane=c%3;c//=3;group=c%r['blocks'];c//=r['blocks'];head=c%r['heads'];seq=c//r['heads']
  assert w[1:6]==[seq,head,w[3],group,lane] and group%2==0
  chunk=w[3];assert sample==(chunk if chunk<4 else chunk-4 if 8<=chunk<12 else 8)
  assert w[6:8]==[chunk%4,chunk&1] and w[8] in (0,1,2)
  if lane:assert lane==(chunk//2 if r.get('quartet') else chunk)%2+1
  dt=lambda x,y:(w[y]-w[x])&0xffffffff
  elapsed={}
  if lane:
   for x,y,k in ((16,17,'gate_done'),(18,19,'half0_done'),(30,33,'score_wait_and_DMA'),(33,34,'S2_Vector_done'),(34,35,'MA_store_done'),(35,36,'solve_release')):
    assert w[x] and w[y];elapsed[k]=dt(x,y);assert elapsed[k]<1<<31
   if w[8] in (1,2):
    assert w[23] and w[24];elapsed['projection_done']=dt(23,24)
    if w[8]==1:
     assert dt(24,33)<1<<31
     # v2 A field21/22 were overwritten after projection: use the valid
     # score/cache-return upper bound at field23; never call21 score-done.
     elapsed['half1_to_projection_start']=dt(20,23)
    else:assert dt(36,23)<1<<31
   elapsed['job_elapsed']=dt(16,24 if w[8]==2 else 36)
  else:
   assert w[16] and w[17] and w[18]
   elapsed=dict(S1_wait_and_input_DMA=dt(16,17),S1_load_compute_FIX_done=dt(17,18))
  rows.append(dict(seq=seq,head=head,group=group,lane=lane,chunk=chunk,order=w[8],
      task_local_slot_generation=chunk//4+1,words=w,elapsed=elapsed))
 vector=[x for x in rows if x['lane']]
 # All accepted long/short diagnostic sequences have >=12 chunks.
 # Fail closed on a missing trace object / accidental no-trace binding.
 expected=(len(r['cu'])-1)*r['heads']*9
 assert len(vector)==expected and len(rows)-len(vector)==expected,(path,len(rows),expected)
 # Logical publication observations only, no cross-core timestamp difference.
 covered=[x for x in vector if x['order']==1 and x['words'][43]==0 and x['words'][45]==1]
 partial=[x for x in vector if x['order']==1 and x['words'][47]==0 and x['words'][48]==1]
 # Check observed cache/prefix lifetimes only on the SAME physical AIV.
 # Circular ordering handles one low32 cycle wrap; no cross-core subtraction.
 actors={}
 for x in vector:
  if x['order'] in (1,2):actors.setdefault((x['group'],x['lane']),[]).append(x)
 checked=0
 for actor,samples in actors.items():
  samples.sort(key=lambda x:x['words'][16]);n=len(samples)
  gaps=[(samples[(i+1)%n]['words'][16]-samples[i]['words'][16])&0xffffffff for i in range(n)]
  if n>1:
   cut=max(range(n),key=gaps.__getitem__);assert gaps[cut]>1<<31
   samples=samples[cut+1:]+samples[:cut+1]
  origin=samples[0]['words'][16];last_end=-1
  for x in samples:
   start=(x['words'][16]-origin)&0xffffffff
   end=start+((x['words'][24]-x['words'][16])&0xffffffff)
   assert start>=last_end,(path,actor,'sampled cache lifetime overlap')
   last_end=end;checked+=1
 metrics={}
 for row in rows:
  for key,value in row['elapsed'].items():metrics.setdefault(('AIV_' if row['lane'] else 'AIC_')+key,[]).append(value)
 reports.append(dict(path=str(path.relative_to(a.root)),rows=rows,medians={k:statistics.median(v) for k,v in metrics.items()},
     sampled_cache_intervals_checked=checked,S1_completion_observed_during_projection=len(covered),
     KK_completion_notification_between_projection_probes=len(partial)))
assert reports
a.output.write_bytes(json.dumps(dict(cases=reports,version=a.version,scope='local completion-observed elapsed; perturbed; no busy/cross-clock/additive lower bound',v2_invalid_fields='A21/22 excluded from score timing'),indent=2).encode())
print([(x['path'],x['S1_completion_observed_during_projection'],x['medians']) for x in reports])
