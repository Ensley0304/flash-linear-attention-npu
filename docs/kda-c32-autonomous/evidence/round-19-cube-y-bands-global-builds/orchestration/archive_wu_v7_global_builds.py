from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
out=tmp/'native-wu-cube-y-v7-global-builds-evidence.tar.gz';assert not out.exists()
control=json.loads((b/'native-wu-gamma-h4-global-default-control-v1/map-build.json').read_text())
assert control['objects'][0]['sha256']=='2f0e0184556f28fd30cd05bd98fc03c1ca4e50b68f87aa2fd66ac8c4d649fd8a'
with tarfile.open(out,'w:gz') as tar:
 for stem in ['h4-cube-y-b2','h8-cube-y']:
  for label in ['chunk1','chunk21','short']:
   name=f'native-wu-gamma-{stem}-{label}-v7'
   r=json.loads((b/name/'result.json').read_text());assert r['precision_pass']
   assert json.loads((b/name/'audit.json').read_text())['passed']
   if stem.startswith('h4'):assert r['reference_output_uint8_equal'] and r['reference_state_uint8_equal']
   tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
   ctx=name+('-compact.pt' if label=='short' else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
  name=f'native-wu-gamma-{stem}-paired-short-v7'
  assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
  tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name)
  tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
  t=json.loads((b/name/'task-summary.json').read_text())
  print(json.dumps(dict(name=name,c32=t['C32']['median_us'],c64=t['C64_complete']['median_us'],ratio=t['C64_over_C32'],before=t['baseline_before']['median_us'],after=t['baseline_after']['median_us'])),flush=True)
 for name in ['native-wu-gamma-h4-cube-y-b2-v7','native-wu-gamma-h8-cube-y-v7','global-wu-h4-b2-v1','global-wu-h8-b1-v1','global-wu-h8-b2-v1','native-wu-gamma-h4-global-default-control-v1']:tar.add(b/name,arcname=name)
 for name in ['run_native_wu_cube_y_v7.py','run_global_wu_v1.py','archive_wu_v7_global_builds.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
 for name in ['native-wu-any-idle-v7-cube-y.json','cu-schedule-cpu-current-v1.json']:tar.add(b/'artifacts'/name,arcname='artifacts/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
