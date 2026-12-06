from pathlib import Path
import hashlib,json,torch
torch.set_num_threads(1)
b=Path('/data/codex-kda-c32-peak-a3-20261206'); reports=[]
for label in ('chunk1','wrap','short'):
 name='native-b2-p4-service-'+label+'-v1';p=b/'contexts'/(name+'.pt');c=torch.load(p,map_location='cpu',weights_only=False)
 rows=c['pool_workspace'][-20*1024:].view(torch.uint64).reshape(20,8,16)[:,:,0].tolist();n=c['case']['tokens']//32
 scores=[]
 for i,r in enumerate(rows[:4]):
  assert r[3]==8*n//4 and 0<r[1] and 0<r[2] and r[1]+r[2]<=r[0]
  scores.append(dict(group=i,total_ticks=r[0],ready_wait_ticks=r[1],service_ticks=r[2],jobs=r[3],service_ticks_per_job=r[2]/r[3],service_share_of_local_total=r[2]/r[0],ready_wait_share_of_local_total=r[1]/r[0]))
 result=json.loads((b/name/'result.json').read_text());assert result['precision_pass'] and result['reference_output_uint8_equal'] and result['reference_state_uint8_equal']
 reports.append(dict(name=name,context_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),scores=scores,state_rows=rows[4:],precision_pass=True,reference_output_uint8_equal=True,reference_state_uint8_equal=True))
r=dict(scope='instrumented complete online FULL; observer adds real MTE2_S and FIX_S retirements; local ticks only, no Task speed acceptance or cross-core sum/subtraction',reports=reports)
p=b/'artifacts/native-b2-p4-service-observation-v1.json';assert not p.exists();p.write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(dict(report=str(p),reports=[dict(name=x['name'],scores=x['scores']) for x in reports]),indent=2))
