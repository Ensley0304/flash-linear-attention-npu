from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205');prefix='native-single-free-repeat-ginput-h8'
names=[prefix+'-'+x+'-v1' for x in ['chunk1','wrap','short']];perf=[prefix+'-'+x+'-v1' for x in ['paired-short','paired-short-reverse']]
proof=dict(scope='fifth candidate repeated >=1.8 with small margin; final fresh eight must recheck, no final routing/ATK acceptance',goal_complete=False,measurements={})
for name in names:
 assert json.loads((b/name/'result.json').read_text())['precision_pass'];assert json.loads((b/name/'audit.json').read_text())['passed']
for name in perf:
 assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
 t=json.loads((b/name/'task-summary.json').read_text());assert t['C64_over_C32']>=1.8 and t.get('C64_over_C32_after',1.8)>=1.8;proof['measurements'][name]=t
p=b/'artifacts/native-h8-dense-fifth-target-v1.json';assert not p.exists();p.write_text(json.dumps(proof,indent=2)+'\n');print('PASS original precision and original padded guard, fifth target >=1.8 in both brackets; margin is small',flush=True)
out=tmp/'native-h8-dense-repeat-fifth-target-v1-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for name in names:
  tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log');ctx=name+('-compact.pt' if name.endswith('-short-v1') else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
 for name in perf:
  tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
 for name in ['native-single-free-repeat-ginput-h8-v1','native-single-free-ginput-h8-v1']:tar.add(b/name,arcname=name)
 tar.add(p,arcname='artifacts/'+p.name);tar.add(b/'artifacts/native-single-free-repeat-ginput-any-idle-v1.json',arcname='artifacts/native-single-free-repeat-ginput-any-idle-v1.json')
 for name in ['run_single_free_repeat_ginput_v1.py','archive_fifth_target_repeat.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,repeated_candidate_targets=5,goal_complete=False)),flush=True)
