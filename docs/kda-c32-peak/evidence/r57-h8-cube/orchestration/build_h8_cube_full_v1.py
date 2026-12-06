from pathlib import Path
import json,hashlib,subprocess,sys,tarfile
b=Path('/data/codex-kda-c32-peak-a3-20261206');s=b/'source'
with tarfile.open('/tmp/h8-cube-full-v1-source.tar.gz') as tf:
 for m in tf.getmembers():assert not m.name.startswith('/') and '..' not in Path(m.name).parts and not (s/m.name).exists()
 tf.extractall(s,filter='data')
r=json.loads(Path('/tmp/h8-cube-full-v1-source-sha.json').read_text())
assert all(hashlib.sha256((s/k).read_bytes()).hexdigest()==v for k,v in r.items())
probe=b/'artifacts/h8-cube-schedule-check-v1';assert not probe.exists()
subprocess.run(['g++','-std=c++17','-O2',str(s/'tests/compile/check_kda_c32_h8_cube_schedule.cpp'),'-o',str(probe)],check=True)
result=subprocess.check_output([str(probe)],text=True);(probe.with_suffix('.json')).write_text(result);print('CONTRACT',result,flush=True)
for name,extra in [('h8-slots8-factor-reference-v1',['--factor-reference']),('h8-cube-b2-full-v1',[])]:
 print('START',name,flush=True)
 with (b/'artifacts'/('build-'+name+'.log')).open('w') as f:
  subprocess.run([sys.executable,str(s/'scripts/kda_c32_autonomous/build_peak_state_map.py'),'--output',str(b/name),'--variant-tag','peakfull1',*extra],cwd=s,stdout=f,stderr=subprocess.STDOUT,check=True)
 receipt=json.loads((b/name/'map-build.json').read_text());print('END',name,receipt['objects'][0]['sha256'],receipt['workspace_bytes'],flush=True)
