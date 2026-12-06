from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
out=tmp/'global-wu-score-distance-actual-v3-v4-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for stem,version,accepted in [('h8-b2-score-ahead','v3',True),('h8-b2-distance6','v4',False)]:
  for label in ['chunk1','chunk21','short']:
   name=f'global-wu-{stem}-{label}-{version}';r=json.loads((b/name/'result.json').read_text())
   assert r['precision_pass'] and r['reference_output_uint8_equal'] and r['reference_state_uint8_equal']
   assert json.loads((b/name/'audit.json').read_text())['passed']
   tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
   ctx=name+('-compact.pt' if label=='short' else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
  name=f'global-wu-{stem}-paired-short-{version}'
  assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']==accepted
  tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name)
  tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
 for name in ['global-wu-h8-b2-score-ahead-v3','global-wu-h8-b2-distance6-v4']:tar.add(b/name/'map-build.json',arcname=name+'/map-build.json')
 for name in ['global-wu-score-ahead-any-idle-v3.json','global-wu-distance6-any-idle-v4.json']:tar.add(b/'artifacts'/name,arcname='artifacts/'+name)
 for name in ['run_global_wu_ahead_v3.py','run_global_wu_distance_v4.py','archive_global_score_actual.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
