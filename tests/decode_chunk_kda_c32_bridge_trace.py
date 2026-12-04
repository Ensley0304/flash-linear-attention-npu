"""Lane-local completion tail of the bridge trace; no cross-core subtraction."""
import json,statistics,struct,sys
from pathlib import Path
for item in sys.argv[1:]:
 path=Path(item);m=json.loads(path.read_text());blocks=m['blocks'];heads=m['heads'];seqs=len(m['cu'])-1
 assert m['bridge_trace_matches_production'];summary={};records={}
 for mode,filename in m['trace_files'].items():
  if not (mode.startswith('bridge_') or mode.startswith('slot_')):continue
  blob=(path.parent/Path(filename).name).read_bytes();assert len(blob)==seqs*heads*blocks*3*5*1024
  rows=[];seen=set()
  for o in range(len(blob)//1024):
   v=[struct.unpack_from('<I',blob,o*1024+(i//8)*128+(i%8)*4)[0] for i in range(32)]
   if v[0]!=0x52504c59:continue
   sample=o%5;coord=o//5;lane=coord%3;coord//=3;group=coord%blocks;coord//=blocks;head=coord%heads;seq=coord//heads
   assert (seq,head)==(v[1],v[2])
   if lane==0 or sample==4 or group%2==0:continue
   key=(seq,head,group,lane,v[3]);assert key not in seen;seen.add(key)
   tick=lambda field:v[4+field]
   diff=lambda start,end:(tick(end)-tick(start))&0xffffffff
   row=dict(seq=seq,head=head,group=group,lane=lane,chunk=v[3],
            delta_wait_issue_to_state_done=diff(8,15),D_wait_issue_to_Ccorr_complete=diff(4,5))
   if mode.startswith('bridge_'):
    row['Delta_MTE2_observed_to_state_MTE3_observed']=diff(16,15)
    if mode.split('_')[1] in ('g','dg'):
     row.update(scaled_issue_to_Delta_MTE2_observed=diff(17,16),scaled_completion_observation_wait=diff(19,20))
   # Base trace uses the same KDA_BRIDGE_STATE_TRACE fields too.
   elif mode.startswith('slot_'):row['Delta_MTE2_observed_to_state_MTE3_observed']=diff(16,15)
   rows.append(row)
  expected=sum(sum(point<(b-a)//32 for point in (8,128,512,2048)) for a,b in zip(m['cu'],m['cu'][1:]))*heads*(2 if m['quartet'] else 1)*2
  assert len(rows)==expected,(mode,len(rows),expected)
  keys=set(rows[0])-{'seq','head','group','lane','chunk'}
  summary[mode]={key:statistics.median(r[key] for r in rows) for key in keys};records[mode]=rows
 result=dict(source=str(path),summary=summary,records=records,
  warning='GetSystemCycle local elapsed ticks, sparse added fences, completion observations are upper bounds, not busy; do not sum overlapped intervals')
 path.with_suffix('.bridge-trace.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
 print(path.name,json.dumps(summary))
