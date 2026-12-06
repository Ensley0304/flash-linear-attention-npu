from pathlib import Path
import hashlib,io,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205');s=b/'source'
tools={x:(s/'scripts/kda_c32_autonomous'/x).read_bytes() for x in ['audit_native_context.py','validate_state_map.py','build_native_resident.py']}
with tarfile.open('/tmp/native-dense-cube-corr-v1-source.tar.gz') as tar:tools['audit_native_context-dense-actual-v1.py']=tar.extractfile('scripts/kda_c32_autonomous/audit_native_context.py').read()
old=json.loads((b/'native-cu-cube-corr-h8-v1/map-build.json').read_text());now=json.loads((b/'native-cu-cube-corr-h8-current-index-v2/map-build.json').read_text());assert old['objects'][0]['sha256']==now['objects'][0]['sha256']
names=['native-dense-cube-corr-h8-'+x+'-v1' for x in ['chunk1','wrap','short']];perf=['native-dense-cube-corr-h8-'+x+'-v1' for x in ['paired-short','paired-short-reverse']]
for name in names:
 r=json.loads((b/name/'result.json').read_text());assert r['precision_pass'];a=json.loads((b/name/'audit.json').read_text());assert a['passed'] and a['auditor_sha256']==hashlib.sha256(tools['audit_native_context-dense-actual-v1.py']).hexdigest()
for name in perf:assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
failure=b/'artifacts/native-cu-cube-corr-long-audit-layout-failure-v1.json';assert not failure.exists();failure.write_text(json.dumps(dict(scope='audit harness failure only, before any long-T launch',case='h8-t131072-varlen',actual_tokens=672,original_attention_precision_pass=True,error="RuntimeError: shape '[32, 128]' is invalid for input of size 0",cause='candidate3H per-sequence slots compared to old final-only Native H slots; reference is not a proof of all sequences',recovery='preserved original outputs; fresh v2 reference uses actual3H cu AV-role slots; added explicit reference geometry assertion; thresholds/kernel unchanged'),indent=2)+'\n')
out=tmp/'native-dense-cube-current-v2-evidence.tar.gz';assert not out.exists();print('tools frozen; current CubeCorr object byte-equal to measured short target',flush=True)
with tarfile.open(out,'w:gz') as tar:
 for name in names:
  tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log');ctx=name+('-compact.pt' if name.endswith('-short-v1') else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
 for name in perf:
  tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
 for name in ['native-dense-cube-corr-h8-v1','native-dense-cube-corr-h8-control-v1','native-cu-cube-corr-h8-current-index-v2','native-cu-cube-corr-h8-long-v1','native-cu-cube-corr-h8-long-control-v1','native-cu-cube-corr-h8-long-control-cu-v2','native-single-free-ginput-h8-v1']:tar.add(b/name,arcname=name)
 for name in ['native-cu-cube-corr-h8-control-wrap-long-config-v1','native-cu-cube-corr-h8-wrap-long-config-v1']:
  tar.add(b/name,arcname=name);tar.add(tmp/(name+'.pt'),arcname='contexts/'+name+'.pt');tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
 for name in ['native-dense-cube-corr-any-idle-v1.json','native-cu-cube-corr-long-any-idle-v1.json','native-cu-cube-corr-long-audit-layout-failure-v1.json']:tar.add(b/'artifacts'/name,arcname='artifacts/'+name)
 for name in ['run_dense_cube_corr_v1.py','run_cu_cube_corr_long_v1.py','run_cu_cube_corr_long_v2.py','archive_dense_cube_current.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
 for name,data in tools.items():
  info=tarfile.TarInfo('tools/'+name);info.size=len(data);tar.addfile(info,io.BytesIO(data))
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,current_cube_object_uint8_equal=True,goal_complete=False)),flush=True)
