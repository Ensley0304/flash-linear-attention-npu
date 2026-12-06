from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
prefix='native-h4-cube-corr-b2';names=[prefix+'-'+x+'-v1' for x in ['chunk1','wrap','short']];perf=[prefix+'-'+x+'-v1' for x in ['paired-short','paired-short-reverse']]
proof=dict(scope='seventh candidate repeated full >=1.8; B4 complete implementation rejected at first hardware check, not adopted; final route/eight/ATK still pending',goal_complete=False,measurements={})
for name in names:
 assert json.loads((b/name/'result.json').read_text())['precision_pass'];assert json.loads((b/name/'audit.json').read_text())['passed']
for name in perf:
 assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
 t=json.loads((b/name/'task-summary.json').read_text());assert t['C64_over_C32']>=1.8 and t.get('C64_over_C32_after',1.8)>=1.8;proof['measurements'][name]=t
p=b/'artifacts/native-h4-dense-seventh-target-v1.json';assert not p.exists();p.write_text(json.dumps(proof,indent=2)+'\n');print('PASS original precision, actual beta operands, padded PID guards; seventh candidate repeated >=1.8. B4 fault kept separate.',flush=True)
out=tmp/'native-h4-cube-corr-b2-seventh-target-b4-failure-v1-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for name in names:
  tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log');ctx=name+('-compact.pt' if name.endswith('-short-v1') else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
 for name in perf:
  tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
 for name in ['native-h4-cube-corr-b2-v1','native-h4-cube-corr-b4-v1','native-h4-b2-single-free-ginput-v1']:tar.add(b/name,arcname=name)
 name='native-h4-cube-corr-b4-chunk1-v1';tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
 tar.add(p,arcname='artifacts/'+p.name)
 for name in ['native-h4-cube-corr-any-idle-v1.json','native-h4-cube-schedule-cpu-v1.log']:tar.add(b/'artifacts'/name,arcname='artifacts/'+name)
 for name in ['run_h4_cube_corr_v1.py','archive_h4_seventh_and_b4_failure.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
 tar.add(b/'source/tests/compile/chunk_kda_c32_native_h4_cube_schedule_cpu.cpp',arcname='tools/chunk_kda_c32_native_h4_cube_schedule_cpu.cpp')
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,repeated_candidate_targets=7,goal_complete=False)),flush=True)
