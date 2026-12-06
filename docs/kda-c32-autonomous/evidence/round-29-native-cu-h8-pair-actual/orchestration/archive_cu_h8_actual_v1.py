from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
groups=[('native-cu-pair-h8-actual-v1-evidence.tar.gz','native-cu-pair-h8',
 ['native-cu-h8-batch-control-odd-cu-v1','native-cu-pair-h8-odd-cu-v1','native-cu-pair-h8-wrap-cu-v1','native-cu-pair-h8-short-v1'],
 ['native-cu-pair-h8-paired-short-v1'],
 ['native-cu-pair-h8-batch-v1','native-cu-h8-batch-control-v1','native-cu-pair-h8-trace-v2','native-cu-pair-h8-trace-off-control-v2'],
 ['run_native_cu_pair_v1.py','run_cu_pair_trace_v2.py'],['native-cu-pair-any-idle-v1.json']),
 ('native-cu-av-roles-h8-actual-v1-evidence.tar.gz','native-cu-av-roles-h8',
 ['native-cu-av-roles-h8-odd-cu-v1','native-cu-av-roles-h8-wrap-cu-v1','native-cu-av-roles-h8-short-v1'],
 ['native-cu-av-roles-h8-paired-short-v1','native-cu-av-roles-h8-paired-short-reverse-v1'],
 ['native-cu-av-roles-h8-v1','native-cu-h8-batch-control-v1'],
 ['run_cu_av_roles_v1.py'],['native-cu-av-roles-any-idle-v1.json'])]
for filename,prefix,names,perf,builds,scripts,artifacts in groups:
 proof=dict(scope='complete private H8 cu candidate only; no final eight/ATK/public adoption',goal_complete=False,precision=[],measurements={})
 for name in names:
  r=json.loads((b/name/'result.json').read_text());assert r['precision_pass']
  if not name.startswith('native-cu-h8-batch-control'):assert r['reference_output_uint8_equal'] and r['reference_state_uint8_equal']
  assert json.loads((b/name/'audit.json').read_text())['passed'];proof['precision'].append(name)
 for name in perf:
  assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
  proof['measurements'][name]=json.loads((b/name/'task-summary.json').read_text())
 if prefix=='native-cu-pair-h8':
  diag=b/'native-cu-pair-h8-diagnostic-v2'
  assert json.loads((diag/'diagnostic-guard.json').read_text())['no_foreign_observed_in_padded_windows']
  assert json.loads((diag/'diagnostic-summary.json').read_text())['accepted_diagnostic']
  x=json.loads((b/builds[0]/'map-build.json').read_text());y=json.loads((b/builds[-1]/'map-build.json').read_text())
  assert x['objects'][0]['sha256']==y['objects'][0]['sha256'];proof['trace_off_object_byte_equal']=True
 proof_path=b/'artifacts'/(prefix+'-actual-proof-v1.json');assert not proof_path.exists();proof_path.write_text(json.dumps(proof,indent=2)+'\n')
 out=tmp/filename;assert not out.exists()
 with tarfile.open(out,'w:gz') as tar:
  for name in names:
   tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
   ctx=name+('-compact.pt' if name.endswith('-short-v1') else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
  for name in perf:
   tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
  if prefix=='native-cu-pair-h8':
   tar.add(diag,arcname=diag.name);tar.add(tmp/('profile-'+diag.name),arcname='profile-'+diag.name)
  for name in builds:tar.add(b/name,arcname=name)
  for name in artifacts:tar.add(b/'artifacts'/name,arcname='artifacts/'+name)
  tar.add(proof_path,arcname='artifacts/'+proof_path.name)
  for name in scripts:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
  tar.add(b/'source/scripts/kda_c32_autonomous/audit_native_context.py',arcname='tools/audit_native_context.py')
  for name in ['chunk_kda_c32_cu_pair_schedule_cpu.cpp','chunk_kda_c32_cu_split_schedule_cpu.cpp']:
   tar.add(b/'source/tests/compile'/name,arcname='tools/'+name)
  tar.add(Path('/tmp/archive_cu_h8_actual_v1.py'),arcname='orchestration/archive_cu_h8_actual_v1.py')
 print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
