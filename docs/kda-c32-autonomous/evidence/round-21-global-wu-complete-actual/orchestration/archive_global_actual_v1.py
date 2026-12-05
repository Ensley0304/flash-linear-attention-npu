from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
out=tmp/'global-wu-complete-actual-v1-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for stem in ['h4-b2','h8-b1','h8-b2']:
  for label in ['chunk1','chunk21','short']:
   name=f'global-wu-{stem}-{label}-v1';r=json.loads((b/name/'result.json').read_text())
   assert r['precision_pass'] and r['reference_output_uint8_equal'] and r['reference_state_uint8_equal']
   assert json.loads((b/name/'audit.json').read_text())['passed']
   tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
   ctx=name+('-compact.pt' if label=='short' else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
  name=f'global-wu-{stem}-paired-short-v1'
  assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
  tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name)
  tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
  t=json.loads((b/name/'task-summary.json').read_text())
  print(json.dumps(dict(name=name,c32=t['C32']['median_us'],c64=t['C64_complete']['median_us'],ratio=t['C64_over_C32'],before=t['baseline_before']['median_us'],after=t['baseline_after']['median_us'])),flush=True)
 for name in ['global-wu-h4-b2-v1','global-wu-h8-b1-v1','global-wu-h8-b2-v1']:tar.add(b/name/'map-build.json',arcname=name+'/map-build.json')
 tar.add(b/'artifacts/global-wu-any-idle-v1.json',arcname='artifacts/global-wu-any-idle-v1.json')
 for name in ['run_global_wu_v1.py','archive_global_actual_v1.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
