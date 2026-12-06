from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
out=tmp/'global-wu-opportunistic-actual-v6-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for stem in ['h8-b2-opportunistic','h8-b1-opportunistic','h4-b2-opportunistic']:
  for label in ['chunk1','chunk21','short']:
   name=f'global-wu-{stem}-{label}-v6';r=json.loads((b/name/'result.json').read_text())
   assert r['precision_pass'] and r['reference_output_uint8_equal'] and r['reference_state_uint8_equal']
   assert json.loads((b/name/'audit.json').read_text())['passed']
   tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
   ctx=name+('-compact.pt' if label=='short' else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
  name=f'global-wu-{stem}-paired-short-v6'
  assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
  tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name)
  tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
 for name in ['global-wu-h8-b2-opportunistic-v6','global-wu-h8-b1-opportunistic-v6','global-wu-h4-b2-opportunistic-v6']:tar.add(b/name/'map-build.json',arcname=name+'/map-build.json')
 tar.add(b/'artifacts/global-wu-opportunistic-any-idle-v6.json',arcname='artifacts/global-wu-opportunistic-any-idle-v6.json')
 for name in ['run_global_wu_v6.py','archive_global_v6_actual.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
 for name in ['validate_state_map.py','audit_native_context.py']:tar.add(b/'source/scripts/kda_c32_autonomous'/name,arcname='current-tools/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
