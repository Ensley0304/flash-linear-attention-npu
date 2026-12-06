from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
build=json.loads((b/'native-cu-parallel-h4-batch-v1/map-build.json').read_text())
current=json.loads((b/'native-cu-parallel-h4-current-index-v2/map-build.json').read_text())
assert build['objects'][0]['sha256']==current['objects'][0]['sha256']
names=['native-cu-h4-batch-control-odd-cu-v1','native-cu-parallel-h4-odd-cu-v1','native-cu-parallel-h4-wrap-cu-v1','native-cu-parallel-h4-short-v1','native-cu-parallel-h4-wrap-long-config-v1','native-cu-parallel-h4-long-v1']
perf=['native-cu-parallel-h4-paired-short-v1','native-cu-parallel-h4-paired-short-reverse-v1','native-cu-parallel-h4-paired-long-v1','native-cu-parallel-h4-paired-long-reverse-v1']
proof=dict(scope='two candidate cases, full original precision and repeated complete >=1.8; not final eight/production routing/ATK acceptance',goal_complete=False,current_h4_rebuild_uint8_equal=True,measurements={})
for name in names:
 r=json.loads((b/name/'result.json').read_text());assert r['precision_pass']
 if name.startswith('native-cu-parallel'):assert r['reference_output_uint8_equal'] and r['reference_state_uint8_equal']
 assert json.loads((b/name/'audit.json').read_text())['passed']
for name in perf:
 assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
 t=json.loads((b/name/'task-summary.json').read_text());assert t['C64_over_C32']>=1.8 and t.get('C64_over_C32_after',1.8)>=1.8
 proof['measurements'][name]=t
p=b/'artifacts/native-cu-h4-first-two-targets.json';assert not p.exists();p.write_text(json.dumps(proof,indent=2)+'\n')
out=tmp/'native-cu-parallel-h4-short-long-actual-v1-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for name in names:
  tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
  full=name in ['native-cu-parallel-h4-short-v1','native-cu-parallel-h4-long-v1'];ctx=name+('-compact.pt' if full else '.pt')
  tar.add(tmp/ctx,arcname='contexts/'+ctx)
 for name in perf:
  tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name)
  tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
 for name in ['native-cu-parallel-h4-batch-v1','native-cu-h4-batch-control-v1','native-cu-parallel-h4-long-batch-v1','native-cu-h4-long-batch-control-v1','native-cu-parallel-h4-current-index-v2']:tar.add(b/name,arcname=name)
 for name in ['native-cu-parallel-any-idle-v1.json','native-cu-parallel-long-any-idle-v1.json','native-cu-h4-first-two-targets.json']:tar.add(b/'artifacts'/name,arcname='artifacts/'+name)
 for name in ['run_native_cu_parallel_v1.py','run_native_cu_parallel_long_v1.py','archive_native_cu_h4_actual.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,repeated_candidate_targets=2,goal_complete=False)),flush=True)
