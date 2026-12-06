from pathlib import Path
import hashlib,io,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205');s=b/'source'
tools={x:(s/'scripts/kda_c32_autonomous'/x).read_bytes() for x in ['audit_native_context.py','validate_state_map.py','build_native_resident.py']}
prefix='native-cu-cube-corr-h8';names=[prefix+'-'+x+'-v1' for x in ['odd-cu','wrap-cu','short']];perf=[prefix+'-'+x+'-v1' for x in ['paired-short','paired-short-reverse']]
for name in names:
 assert json.loads((b/name/'result.json').read_text())['precision_pass'];audit=json.loads((b/name/'audit.json').read_text());assert audit['passed']
 assert audit['auditor_sha256']==hashlib.sha256(tools['audit_native_context.py']).hexdigest()
for name in perf:
 assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
 t=json.loads((b/name/'task-summary.json').read_text());assert t['C64_over_C32']>=1.8 and t.get('C64_over_C32_after',1.8)>=1.8
out=tmp/'native-cu-cube-corr-h8-third-target-v1-evidence.tar.gz';assert not out.exists()
print('Actual tool snapshots frozen in memory before archive.',flush=True)
with tarfile.open(out,'w:gz') as tar:
 for name in names:
  tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log');ctx=name+('-compact.pt' if name.endswith('-short-v1') else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
 for name in perf:
  tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
 for name in ['native-cu-cube-corr-h8-v1','native-cu-av-ginput-h8-v1']:tar.add(b/name,arcname=name)
 for name in ['native-cu-cube-corr-any-idle-v1.json','native-cu-cube-corr-h8-third-target-v1.json']:tar.add(b/'artifacts'/name,arcname='artifacts/'+name)
 for name in ['run_cu_cube_corr_v1.py','check_cube_corr_milestone.py','archive_cube_corr_actual.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
 for name,data in tools.items():
  info=tarfile.TarInfo('tools/'+name);info.size=len(data);tar.addfile(info,io.BytesIO(data))
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,repeated_candidate_targets=3,goal_complete=False)),flush=True)
