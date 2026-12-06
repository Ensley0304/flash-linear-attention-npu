from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
prefix='native-cu-av-repeat-h8';names=[prefix+'-'+x+'-v1' for x in ['odd-cu','wrap-cu','short']];perf=[prefix+'-'+x+'-v1' for x in ['paired-short','paired-short-reverse']]
for name in names:
 assert json.loads((b/name/'result.json').read_text())['precision_pass'];assert json.loads((b/name/'audit.json').read_text())['passed']
for name in perf:assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
old=json.loads((b/'native-cu-av-ginput-h8-v1/map-build.json').read_text());control=json.loads((b/'native-cu-av-repeat-off-control-v1/map-build.json').read_text());assert old['objects'][0]['sha256']==control['objects'][0]['sha256']
out=tmp/'native-cu-av-repeat-h8-actual-v1-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for name in names:
  tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log');ctx=name+('-compact.pt' if name.endswith('-short-v1') else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
 for name in perf:
  tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
 for name in ['native-cu-av-repeat-h8-v1','native-cu-av-repeat-off-control-v1','native-cu-av-ginput-h8-v1']:tar.add(b/name,arcname=name)
 tar.add(b/'artifacts/native-cu-av-repeat-any-idle-v1.json',arcname='artifacts/native-cu-av-repeat-any-idle-v1.json')
 for name in ['run_cu_av_repeat_v1.py','archive_cu_repeat_actual.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,default_off_object_uint8_equal=True)),flush=True)
