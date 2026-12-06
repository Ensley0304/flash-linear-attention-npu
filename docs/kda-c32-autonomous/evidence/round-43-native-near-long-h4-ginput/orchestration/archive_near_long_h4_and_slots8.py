from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205');s=b/'source'
jobs=[('native-near-long-h4-ginput-v1-evidence.tar.gz',[
 ('native-single-free-repeat-ginput-long-h8',['wrap-long-config','long'],['paired-long','paired-long-reverse'],'native-single-free-repeat-ginput-long-any-idle-v1.json','run_native_h8_dense_long_v1.py'),
 ('native-h4-b2-ginput',['chunk1','wrap','short'],['paired-short','paired-short-reverse'],'native-h4-b2-ginput-any-idle-v1.json','run_native_h4_ginput_v1.py')],['native-single-free-repeat-ginput-h8-v1','native-single-free-ginput-h8-v1','native-h4-b2-ginput-v1','native-h4-b2-batch-control-v1']),
 ('native-slots8-h4-complete-v1-evidence.tar.gz',[
 ('native-slots8-h4-b2-ginput',['chunk1','wrap','short'],['paired-short','paired-short-reverse'],'native-slots8-h4-b2-ginput-any-idle-v1.json','run_native_slots8_v1.py')],['native-slots8-h4-b2-ginput-v1','native-h4-b2-ginput-v1'])]
for filename,rows,builds in jobs:
 out=tmp/filename;assert not out.exists()
 with tarfile.open(out,'w:gz') as tar:
  for prefix,accuracy,performance,availability,script in rows:
   for label in accuracy:
    name=prefix+'-'+label+'-v1';r=json.loads((b/name/'result.json').read_text());assert r['precision_pass'];assert json.loads((b/name/'audit.json').read_text())['passed']
    if not prefix.startswith('native-single-free-repeat'):assert r['reference_output_uint8_equal'] and r['reference_state_uint8_equal']
    tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log');ctx=name+('-compact.pt' if label in ['short','long'] else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
   for label in performance:
    name=prefix+'-'+label+'-v1';assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
    tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
   tar.add(b/'artifacts'/availability,arcname='artifacts/'+availability);tar.add(Path('/tmp')/script,arcname='orchestration/'+script)
  for name in builds:tar.add(b/name,arcname=name)
  if 'slots8' in filename:
   tar.add(b/'artifacts/native-slots8-layout-cpu-v1.log',arcname='artifacts/native-slots8-layout-cpu-v1.log')
   tar.add(s/'tests/compile/chunk_kda_c32_native_slots8_layout_cpu.cpp',arcname='tools/chunk_kda_c32_native_slots8_layout_cpu.cpp')
  for name in ['build_native_resident.py','validate_state_map.py','audit_native_context.py']:tar.add(s/'scripts/kda_c32_autonomous'/name,arcname='tools/'+name)
  tar.add(Path('/tmp/archive_near_long_h4_and_slots8.py'),arcname='orchestration/archive_near_long_h4_and_slots8.py')
 print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,goal_complete=False)),flush=True)
