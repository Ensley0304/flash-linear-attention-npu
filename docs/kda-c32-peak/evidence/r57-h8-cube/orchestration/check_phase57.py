from pathlib import Path
import json,hashlib
b=Path('/data/codex-kda-c32-peak-a3-20261206');a=b/'artifacts';out=a/'round57-pre-eight-phase-summary.json'
rows=[]
for label in ('short','long'):
 names=['h8-cube-b2-full-'+label+'-task-v1','h8-cube-b2-full-'+label+'-task-reverse-v1'];reports=[]
 for name in names:
  r=json.loads((b/name/'result.json').read_text());guard=json.loads((b/name/'measurement-guard.json').read_text());stat=json.loads((b/name/'task-summary.json').read_text())
  assert guard['no_foreign_observed_in_padded_windows'];assert r['loaded']['sha256']=='0d1653a6a61a122a327070e78e56dcda7b81654c8f0e36e191fe861a2900658e'
  expected=json.loads((Path('/data/codex-kda-c32-autonomous-a3-20261205')/('final-direct-v1-h8-t'+('16384' if label=='short' else '131072')+'-dense-task')/'result.json').read_text())
  assert r['c64_runtime_identity']==expected['c64_runtime_identity']
  reports.append(dict(name=name,statistics=stat,c64_identity_equal_round53=True,original_PID_guard_pass=True))
 precision=json.loads((b/('h8-cube-b2-full-'+label+'-v1')/'result.json').read_text());audit=json.loads((b/('h8-cube-b2-full-'+label+'-v1')/'audit.json').read_text())
 assert precision['precision_pass'] and audit['passed']
 rows.append(dict(size=label,original_attention_precision_pass=True,auxiliary_state_strict=precision['state_mixed_auxiliary']['result'],actual_factor_audit_pass=True,reports=reports))
assert not out.exists();out.write_text(json.dumps(dict(scope='phase57 original targeted precision and full timings; final eight acceptance remains separate',object_sha256='0d1653a6a61a122a327070e78e56dcda7b81654c8f0e36e191fe861a2900658e',rows=rows),indent=2)+'\n');print('Phase57 short/long exact loaded objects, original guards, C64 identity and original precision checked.')
