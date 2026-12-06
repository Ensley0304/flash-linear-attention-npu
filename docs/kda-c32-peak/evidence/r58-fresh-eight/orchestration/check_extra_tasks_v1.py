from pathlib import Path
import json,csv,collections
b=Path('/data/codex-kda-c32-peak-a3-20261206');r=json.loads((b/'artifacts/round58-final-audit-v1.json').read_text());counts=collections.Counter();examples=[]
for row in r['rows']:
 for rep in row['reports']:
  result=json.loads((Path(rep['path'])/'result.json').read_text());names={result['loaded']['entry'],result.get('timing_baseline_identity',result['baseline'])['entry']}
  with open(rep['csv'],encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
  other=[x for x in raw if x['Op Name'] not in names and not any(x['Op Name'].endswith('_'+s+'_'+s) for s in ('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize'))]
  counts.update(x['Op Name'] for x in other)
  if other:examples.append(dict(case=row['case'],suffix=Path(rep['path']).name,other=[{k:x[k] for k in ('Op Name','Task Duration(us)','Task Start Time(us)') if k in x} for x in other],measurement_windows=result['measurement_windows']))
print(json.dumps(dict(other_counts=counts,examples=examples[:2]),indent=2))
(b/'artifacts/round58-extra-task-audit-v1.json').write_text(json.dumps(dict(other_counts=counts,examples=examples),indent=2)+'\n')
