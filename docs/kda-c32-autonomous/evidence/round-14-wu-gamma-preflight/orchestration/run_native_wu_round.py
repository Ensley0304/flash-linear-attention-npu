from pathlib import Path
import os,subprocess,sys
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='0'
for label,tokens in [('chunk1',32),('chunk21',672),('short',None)]:
 name='native-wu-gamma-h4-'+label+'-v1';log=b/'artifacts'/(name+'.log');assert not log.exists()
 args=[sys.executable,str(s/'scripts/kda_c32_autonomous/validate_state_map.py'),'--build',str(b/'native-wu-gamma-h4-v1'),'--baseline-build',str(b/'baseline-build'),'--reference-map-build',str(b/'native-unified-h4-bands2-batch-v13'),'--case','h4-t16384-dense','--card','0','--chip','0','--host-poison','--wait-idle-seconds','600','--output',str(b/name),'--dump-context',str(tmp/(name+'.pt'))]
 if tokens:args+=['--diagnostic-tokens',str(tokens),'--repeat','1']
 print('START',name,flush=True)
 with log.open('w') as f:r=subprocess.run(args,cwd=s,stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 if r.returncode:raise RuntimeError(str(log))
name='native-wu-gamma-h4-paired-short-v1';log=b/'artifacts'/(name+'.log');assert not log.exists()
args=[sys.executable,str(s/'scripts/kda_c32_autonomous/profile_state_map.py'),'--build',str(b/'native-wu-gamma-h4-v1'),'--baseline-build',str(b/'baseline-build'),'--reference-map-build',str(b/'native-unified-h4-bands2-batch-v13'),'--case','h4-t16384-dense','--card','0','--chip','0','--host-poison','--output',str(b/name),'--profile-dir',str(tmp/('profile-'+name))]
print('START',name,flush=True)
with log.open('w') as f:r=subprocess.run(args,cwd=s,stdout=f,stderr=subprocess.STDOUT)
print('END',name,r.returncode,flush=True)
