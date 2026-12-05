from pathlib import Path
import os,subprocess,sys
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='14'
for reverse in (False,True):
 name='native-v6-taskonly-h8-short-'+('reverse' if reverse else 'forward')
 log=b/'artifacts'/(name+'.log');assert not log.exists()
 args=[sys.executable,str(b/'source/scripts/kda_c32_autonomous/profile_state_map.py'),'--build',str(b/'native-resident-h8-packed-v6'),'--baseline-build',str(b/'baseline-build'),'--case','h8-t16384-dense','--card','7','--chip','0','--host-poison','--output',str(b/name),'--profile-dir',str(tmp/('profile-'+name))]
 if reverse:args+=['--reverse-bracket']
 print('START',name,flush=True)
 with log.open('w') as f:r=subprocess.run(args,cwd=b/'source',stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 # A rejected/failed collection remains raw evidence, not an accepted speed.
