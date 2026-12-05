from pathlib import Path
import os,subprocess,sys
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='14'
def run(name,script,extra,required=True):
 log=b/'artifacts'/(name+'.log');assert not log.exists()
 cmd=[sys.executable,str(s/'scripts/kda_c32_autonomous'/script),'--baseline-build',str(b/'baseline-build'),'--case','h8-t16384-dense','--card','7','--chip','0','--host-poison','--build',str(b/'native-dynamic-h8-c6-v14'),'--reference-map-build',str(b/'native-unified-v10'),'--output',str(b/name),*extra]
 print('START',name,flush=True)
 with log.open('w') as f:r=subprocess.run(cmd,cwd=s,stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 if required and r.returncode:raise RuntimeError(str(log))
for label,tokens in [('chunk1',32),('chunk21',672),('short',None)]:
 name='native-dynamic-h8-c6-'+label+'-v14';args=['--expect-reference-uint8','--wait-idle-seconds','600','--dump-context',str(tmp/(name+'.pt'))]
 if tokens:args+=['--diagnostic-tokens',str(tokens),'--repeat','1']
 run(name,'validate_state_map.py',args)
name='native-dynamic-h8-c6-paired-short-v14'
run(name,'profile_state_map.py',['--profile-dir',str(tmp/('profile-'+name))],False)
