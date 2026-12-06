from pathlib import Path
import hashlib,json,subprocess,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
n='native-cu-av-roles-h8-diagnostic-v2';r=json.loads((b/n/'result.json').read_text())
assert r['precision_pass'] and r['reference_output_uint8_equal'] and r['reference_state_uint8_equal']
assert json.loads((b/n/'diagnostic-guard.json').read_text())['no_foreign_observed_in_padded_windows']
assert json.loads((b/n/'diagnostic-summary.json').read_text())['accepted_diagnostic']
for name in ['cu_pair','cu_split']:
 source=s/'tests/compile'/('chunk_kda_c32_'+name+'_schedule_cpu.cpp');exe=tmp/('native-'+name+'-cpu-v2')
 subprocess.run(['g++','-std=c++17','-O2','-I'+str(s),str(source),'-o',str(exe)],check=True)
 run=subprocess.run([str(exe)],check=True,text=True,capture_output=True)
 (b/'artifacts'/('native-'+name+'-cpu-v2.json')).write_text(json.dumps(dict(scope='CPU-only audit of shared actual kernel index/role header; no NPU speed or precision claim',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),stdout=run.stdout),indent=2)+'\n')
out=tmp/'native-cu-av-roles-diagnostic-v2-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for name in [n,'native-cu-av-roles-h8-trace-v2','native-cu-av-roles-h8-trace-off-control-v2']:tar.add(b/name,arcname=name)
 tar.add(tmp/('profile-'+n),arcname='profile-'+n)
 for name in ['native-cu_pair-cpu-v2.json','native-cu_split-cpu-v2.json','build-cu-av-trace-v2.log','build-cu-av-trace-off-v2.log']:tar.add(b/'artifacts'/name,arcname='artifacts/'+name)
 for name in ['run_cu_av_trace_v2.py','archive_cu_av_trace_v2.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
 for name in ['build_native_resident.py','validate_state_map.py','audit_native_context.py']:tar.add(s/'scripts/kda_c32_autonomous'/name,arcname='tools/'+name)
 for name in ['cu_pair','cu_split']:tar.add(s/'tests/compile'/('chunk_kda_c32_'+name+'_schedule_cpu.cpp'),arcname='tools/'+name+'_cpu.cpp')
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
