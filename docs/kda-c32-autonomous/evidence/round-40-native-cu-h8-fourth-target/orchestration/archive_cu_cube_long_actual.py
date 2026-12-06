from pathlib import Path
import hashlib,io,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205');s=b/'source'
tools={x:(s/'scripts/kda_c32_autonomous'/x).read_bytes() for x in ['audit_native_context.py','validate_state_map.py','build_native_resident.py']}
names=['native-cu-cube-corr-h8-'+x+'-v2' for x in ['control-wrap-long-config','wrap-long-config','control-long','long']]
perf=['native-cu-cube-corr-h8-'+x+'-v2' for x in ['paired-long','paired-long-reverse']]
proof=dict(scope='four candidate cases repeated complete >=1.8; not final eight/adaptation/ATK',goal_complete=False,precision=[],measurements={})
for name in names:
 r=json.loads((b/name/'result.json').read_text());assert r['precision_pass'];a=json.loads((b/name/'audit.json').read_text());assert a['passed'];proof['precision'].append(name)
 assert a['auditor_sha256']==hashlib.sha256(tools['audit_native_context.py']).hexdigest()
for name in perf:
 assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
 t=json.loads((b/name/'task-summary.json').read_text());assert t['C64_over_C32']>=1.8 and t.get('C64_over_C32_after',1.8)>=1.8;proof['measurements'][name]=t
p=b/'artifacts/native-cu-cube-corr-four-cu-targets-v2.json';assert not p.exists();p.write_text(json.dumps(proof,indent=2)+'\n')
print('PASS original precision, actual per-sequence beta operands and padded PID guards; repeated candidate targets4/8',flush=True)
out=tmp/'native-cu-cube-corr-h8-long-four-cu-targets-v2-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for name in names:
  tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log');ctx=name+('-compact.pt' if 'wrap' not in name else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
 for name in perf:
  tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
 for name in ['native-cu-cube-corr-h8-long-v1','native-cu-cube-corr-h8-long-control-cu-v2']:tar.add(b/name,arcname=name)
 tar.add(p,arcname='artifacts/'+p.name);tar.add(b/'artifacts/native-cu-cube-corr-long-any-idle-v2.json',arcname='artifacts/native-cu-cube-corr-long-any-idle-v2.json')
 for name in ['run_cu_cube_corr_long_v2.py','archive_cu_cube_long_actual.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
 for name,data in tools.items():
  info=tarfile.TarInfo('tools/'+name);info.size=len(data);tar.addfile(info,io.BytesIO(data))
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,repeated_candidate_targets=4,goal_complete=False)),flush=True)
