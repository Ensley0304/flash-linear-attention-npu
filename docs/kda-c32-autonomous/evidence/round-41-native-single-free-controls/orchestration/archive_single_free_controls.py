from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
prefixes=['native-single-free-ginput-h8','native-single-free-merged-ginput-h8'];out=tmp/'native-single-free-merged-ginput-h8-actual-v1-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for prefix in prefixes:
  for label in ['chunk1','wrap','short']:
   name=prefix+'-'+label+'-v1';r=json.loads((b/name/'result.json').read_text());assert r['precision_pass'] and r['reference_output_uint8_equal'] and r['reference_state_uint8_equal'];assert json.loads((b/name/'audit.json').read_text())['passed']
   tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log');ctx=name+('-compact.pt' if label=='short' else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
  for label in ['paired-short','paired-short-reverse']:
   name=prefix+'-'+label+'-v1';assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
   tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
  tar.add(b/(prefix+'-v1'),arcname=prefix+'-v1')
 for name in ['native-dense-cube-corr-h8-control-v1']:tar.add(b/name,arcname=name)
 for name in ['native-single-free-ginput-any-idle-v1.json','native-single-free-merged-ginput-any-idle-v1.json']:tar.add(b/'artifacts'/name,arcname='artifacts/'+name)
 for name in ['run_single_free_ginput_v1.py','run_single_free_merged_ginput_v1.py','archive_single_free_controls.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
