from pathlib import Path
import os,subprocess,sys
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='14'
jobs=[('native-unified-taskonly-h4-t16384-varlen-v10-r3','profile_state_map.py','h4-t16384-varlen',['--build',str(b/'native-unified-v10')],False),
 ('native-bands2-batch-h4-short-v13','validate_state_map.py','h4-t16384-dense',['--build',str(b/'native-unified-h4-bands2-batch-v13'),'--reference-map-build',str(b/'native-unified-bands2-v12'),'--wait-idle-seconds','600'],True),
 ('native-bands2-batch-paired-h4-short-v13','profile_state_map.py','h4-t16384-dense',['--build',str(b/'native-unified-h4-bands2-batch-v13'),'--reference-map-build',str(b/'native-unified-bands2-v12')],False)]
for name,script,case,extra,required in jobs:
 log=b/'artifacts'/(name+'.log');assert not log.exists()
 args=[sys.executable,str(s/'scripts/kda_c32_autonomous'/script),'--baseline-build',str(b/'baseline-build'),'--case',case,'--card','7','--chip','0','--host-poison','--output',str(b/name),*extra]
 if script.startswith('profile'):args+=['--profile-dir',str(tmp/('profile-'+name))]
 else:args+=['--dump-context',str(tmp/(name+'.pt'))]
 print('START',name,flush=True)
 with log.open('w') as f:r=subprocess.run(args,cwd=s,stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 if required and r.returncode:raise RuntimeError(f'{name}: {log}')
