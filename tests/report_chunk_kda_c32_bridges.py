"""Verify archived bridge factorial evidence and raw exact-name task scope."""
import csv,json,hashlib,statistics
from pathlib import Path
import sys
r=Path(sys.argv[1]);out={};rules=set()
for folder,count,configs,full in [('core-v1',3,['d','g','dg'],False),('full-v1',8,['d','g','dg'],True),
 ('delta-core-v1',3,['g','dg','l','gl','dl','dgl'],False),('delta-full-v1',8,['g','dg','l','gl','dl','dgl'],True)]:
 rows=json.loads((r/folder/'summary.json').read_text());assert len(rows)==count
 for x in rows:
  assert x['valid'] and not x['unknown_or_external_pids']
  target='full' if full else 'h'
  raw=[]
  for p in (r/folder/x['case']).rglob('op_summary_*.csv'):raw+=list(csv.DictReader(p.open(encoding='utf-8-sig')))
  names=[f'chunk_kda_c32_replay_{target}_slots']+[f'chunk_kda_c32_replay_{target}_bridge_{c}' for c in configs]+[f'chunk_kda_c32_replay_{target}_slots']
  if full:names+=['chunk_kda_c32_replay_full']
  expected=[n for n in names for _ in range(7)]
  if full:expected += [f'aclnnChunkKdaFwdV2_{n}_{n}' for _ in range(7) for n in ('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize')]
  assert [x['Op Name'] for x in raw[-len(expected):]]==expected
  data=json.loads((r/folder/(x['case']+'.json')).read_text());assert data['explicit_hardware_sync_base'] and not data['timing_output_final_state']
  acc=json.loads((r/Path(x['accuracy'])).read_text());assert acc['mixed_original_output']['result']
  rules.add(acc['mixed_rule']['sha256'])
  for c in configs:
   p=acc['bridge_precision'][c];assert p['mixed_output']['result'] and p['output']['nonfinite']==0 and p['state']['nonfinite']==0
   stats=x['variants'][c];assert len(stats['samples_us'])==5 and statistics.median(stats['samples_us'])==stats['median_us']
   for mode in ('full','ho','h'):
    key=f'bridge_{c}_{mode}';assert acc['loaded_objects'][key]['sha256']==data['loaded_objects'][key]['sha256']
 out[folder]=rows
confirm=json.loads((r/'confirm-v1/summary.json').read_text());assert len(confirm)==8 and all(x['valid'] for x in confirm)
out['confirmation']=confirm
for folder in ('short-v1','delta-short-v1'):
 ps=list((r/folder).glob('*.json'));assert len(ps)==12
 for p in ps:
  x=json.loads(p.read_text());assert x['bridge_bytewise']['g']
  if folder=='delta-short-v1':assert x['bridge_bytewise']['gl'] and x['bridge_bytewise']['dgl']
for name in ('d-probe-results.json','delta-probe-results.json'):assert len(json.loads((r/name).read_text()))==16
assert len(json.loads((r/'gamma-probe-results.json').read_text()))==8
out['stress']={}
for p in (r/'delta-stress-v1').glob('*.json'):
 x=json.loads(p.read_text());assert all(v['mixed_output']['result'] and v['output']['nonfinite']==0 and v['state']['nonfinite']==0 for v in x['bridge_precision'].values());out['stress'][p.stem]=x['bridge_precision']
assert len(out['stress'])==3
out['precision']={}
for folder in ('accuracy-full-v1','delta-accuracy-full-v1'):
 out['precision'][folder]={}
 for p in (r/folder).glob('*.json'):
  x=json.loads(p.read_text());assert x['c64_output_precision']['mixed_output']['result']
  out['precision'][folder][p.stem]={k:x[k] for k in ('fp64_output','fp64_state','mixed_original_output','mixed_original_state_auxiliary','mixed_rule','bridge_precision','c64_output_precision')}
assert len(rules)==1;out['mixed_comparator_sha256']=next(iter(rules))
assert all(all(x['fields'].values()) for x in json.loads((r/'input-factory-check.json').read_text())['rows'])
(r/'verified-bridge-report.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8',newline='\n')
print('PASS: 6 core rows, 16 full rows, 8 reverse confirmations, 24 short cases, 32 matrix probes, 8 MIX state probes, 3 long stress; original mixed output gate, finite state; raw task scope/hashes verified')
