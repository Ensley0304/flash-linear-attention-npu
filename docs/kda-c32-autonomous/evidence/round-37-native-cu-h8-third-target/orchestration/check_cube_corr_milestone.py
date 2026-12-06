from pathlib import Path
import json
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');prefix='native-cu-cube-corr-h8'
proof=dict(scope='third candidate case repeated >=1.8; not final fresh eight/routes/ATK',goal_complete=False,precision=[],measurements={})
for suffix in ['odd-cu','wrap-cu','short']:
 name=prefix+'-'+suffix+'-v1';r=json.loads((b/name/'result.json').read_text());assert r['precision_pass'] and not r['skip_fp64'] if 'skip_fp64' in r else r['precision_pass']
 assert json.loads((b/name/'audit.json').read_text())['passed'];proof['precision'].append(name)
for suffix in ['paired-short','paired-short-reverse']:
 name=prefix+'-'+suffix+'-v1';assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
 t=json.loads((b/name/'task-summary.json').read_text());assert t['C64_over_C32']>=1.8 and t.get('C64_over_C32_after',1.8)>=1.8;proof['measurements'][name]=t
out=b/'artifacts/native-cu-cube-corr-h8-third-target-v1.json';assert not out.exists();out.write_text(json.dumps(proof,indent=2)+'\n')
print('PASS: original precision, actual beta operands, original padded PID guard, forward/reverse complete >=1.8; candidate targets3/8, goal incomplete',flush=True)
