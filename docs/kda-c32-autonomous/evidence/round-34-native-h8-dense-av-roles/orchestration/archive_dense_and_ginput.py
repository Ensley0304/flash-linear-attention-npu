from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
groups=[('native-dense-av-roles-h8-actual-v1-evidence.tar.gz','native-dense-av-roles-h8',['chunk1','wrap','short'],['paired-short'],['native-dense-av-roles-h8-v1','native-dense-av-h8-batch-control-v1'],'native-dense-av-roles-any-idle-v1.json','run_dense_av_roles_v1.py'),('native-cu-av-ginput-h8-actual-v1-evidence.tar.gz','native-cu-av-ginput-h8',['odd-cu','wrap-cu','short'],['paired-short','paired-short-reverse'],['native-cu-av-ginput-h8-v1','native-cu-av-early-h8-v1'],'native-cu-av-ginput-any-idle-v1.json','run_cu_av_ginput_v1.py')]
for filename,prefix,accuracy,performance,builds,availability,script in groups:
 names=[prefix+'-'+x+'-v1' for x in accuracy];perf=[prefix+'-'+x+'-v1' for x in performance]
 for name in names:
  r=json.loads((b/name/'result.json').read_text());assert r['precision_pass'] and r['reference_output_uint8_equal'] and r['reference_state_uint8_equal'];assert json.loads((b/name/'audit.json').read_text())['passed']
 for name in perf:assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
 out=tmp/filename;assert not out.exists()
 with tarfile.open(out,'w:gz') as tar:
  for name in names:
   tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log');ctx=name+('-compact.pt' if name.endswith('-short-v1') else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
  for name in perf:
   tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
  for name in builds:tar.add(b/name,arcname=name)
  tar.add(b/'artifacts'/availability,arcname='artifacts/'+availability)
  for name in [script,'archive_dense_and_ginput.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
 print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
