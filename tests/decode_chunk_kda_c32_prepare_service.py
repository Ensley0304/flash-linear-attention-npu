"""Fixed8 P8 stage and actual acquire completions, both parity owners."""
import json,statistics,struct,sys
from pathlib import Path
for name in sys.argv[1:]:
 path=Path(name).resolve();m=json.loads(path.read_text());assert m['prepare_service_trace_schema']==1 and m['bridge_trace_matches_production']
 mode='bridge_dgl_full';p_rows=[];aic=[];c_rows=[]
 blob=(path.parent/Path(m['supply_trace_files'][mode]).name).read_bytes()
 for o in range(len(blob)//1024):
  v=struct.unpack_from('<32I',blob,o*1024)
  if v[0]!=0x53555050:continue
  sample=o%5;coord=o//5;lane=coord%3;coord//=3;group=coord%16;coord//=16;head=coord%8
  assert (v[2],v[3],v[4],v[5])==(head,(8,9,128,129)[sample],group,lane-1)
  assert group==2*head and lane-1==v[3]%2
  dt=lambda x,y:(v[y]-v[x])&0xffffffff
  row=dict(head=head,group=group,lane=lane-1,chunk=v[3])
  for key,x,y in (('FREE',6,7),('gate_complete',8,9),('norm0_complete',10,11),('norm1_complete',16,17),
   ('score0_GM_complete',12,13),('score1_GM_complete',18,19),('projection0_GM_complete',14,15),
   ('projection1_GM_complete',20,21),('S2_score_DMA_complete',23,24),('S2_Vector_complete',24,25),
   ('MA_GM_complete',25,26),('MA_publish',26,27),('gate_start_to_MA_publish',8,27),('factor_publish_to_MA_publish',22,27)):
   row[key]=dt(x,y)
  p_rows.append(row)
 assert len(p_rows)==32 and {x['lane'] for x in p_rows}=={0,1}
 blob=(path.parent/Path(m['trace_files'][mode]).name).read_bytes()
 for o in range(len(blob)//1024):
  v=[struct.unpack_from('<I',blob,o*1024+(i//8)*128+(i%8)*4)[0] for i in range(32)]
  if v[0]!=0x52504c59 or o%5==4:continue
  coord=o//5;lane=coord%3;group=coord//3%16;head=v[2];chunk=v[3]
  assert chunk in (8,9,128,129)
  dt=lambda x,y:(v[4+y]-v[4+x])&0xffffffff
  row=dict(head=head,group=group,lane=lane,chunk=chunk)
  if group%2==0 and lane==0:
   row.update(score_ready_acquire_complete=dt(1,19),S1_GM_L1_complete=dt(19,2),S1_M_FIX_complete=dt(2,3));aic.append(row)
  elif group%2 and lane:
   row.update(factor_acquire_complete=dt(0,21),metadata_DMA_complete=dt(21,22),D_to_Ccorr_GM_complete=dt(4,5),
    solve_epoch_acquire=dt(23,24),Ccorr_solve_to_VecReady1=dt(23,25),Delta_arrived_to_state_GM_complete=dt(16,15),
    Delta_wait_issue_to_state_GM_complete=dt(8,15));c_rows.append(row)
  elif group%2 and lane==0:
   row.update(VecReady1_acquire_complete=dt(19,20));c_rows.append(row)
 assert len(aic)==32 and len(c_rows)==96
 def summary(rows):
  keys=set().union(*(set(x) for x in rows))-{'head','group','lane','chunk'}
  return {key:dict(median=statistics.median(x[key] for x in rows if key in x),min=min(x[key] for x in rows if key in x),max=max(x[key] for x in rows if key in x)) for key in keys}
 report=dict(producer=summary(p_rows),producer_AIC=summary(aic),consumer=summary(c_rows),producer_rows=p_rows,producer_AIC_rows=aic,consumer_rows=c_rows,
  warning='Local elapsed/observed completion with added fences; not busy or a sum/lower bound; no cross-core subtraction')
 path.with_suffix('.prepare-service.decoded.json').write_text(json.dumps(report,indent=2))
 print({role:{key:value['median'] for key,value in report[role].items()} for role in ('producer','producer_AIC','consumer')})
