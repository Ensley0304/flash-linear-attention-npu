from pathlib import Path
import os,subprocess,sys
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='0'
def run(name,script,build,case,extra,ref='native-unified-v10',required=True):
 name+='-card0'
 log=b/'artifacts'/(name+'.log');assert not log.exists()
 cmd=[sys.executable,str(s/'scripts/kda_c32_autonomous'/script),'--baseline-build',str(b/'baseline-build'),'--case',case,'--card','0','--chip','0','--host-poison','--build',str(b/build),'--reference-map-build',str(b/ref),'--output',str(b/name),*extra]
 print('START',name,flush=True)
 with log.open('w') as f:r=subprocess.run(cmd,cwd=s,stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 if required and r.returncode:raise RuntimeError(str(log))
def validate(name,build,case,extra=[],ref='native-unified-v10'):
 run(name,'validate_state_map.py',build,case,['--expect-reference-uint8','--wait-idle-seconds','600','--dump-context',str(tmp/(name+'-card0.pt')),*extra],ref)
def profile(name,build,case,ref='native-unified-v10'):
 run(name,'profile_state_map.py',build,case,['--profile-dir',str(tmp/('profile-'+name+'-card0'))],ref,False)
validate('native-dynamic-h8-c6-chunk21-v15','native-dynamic-h8-c6-v15','h8-t16384-dense',['--diagnostic-tokens','672','--repeat','1'])
validate('native-dynamic-h8-c6-short-v15','native-dynamic-h8-c6-v15','h8-t16384-dense')
profile('native-dynamic-h8-c6-paired-short-v15','native-dynamic-h8-c6-v15','h8-t16384-dense')
validate('native-dynamic-h8-c6-cu-odd-v15','native-dynamic-h8-c6-cu-v15','h8-t16384-varlen',['--diagnostic-tokens','224','--diagnostic-cu','0,32,96,224','--repeat','1'])
validate('native-dynamic-h4-b2-c6-chunk21-v15','native-dynamic-h4-b2-c6-v15','h4-t16384-dense',['--diagnostic-tokens','672','--repeat','1'],'native-unified-h4-bands2-batch-v13')
validate('native-dynamic-h4-b2-c6-short-v15','native-dynamic-h4-b2-c6-v15','h4-t16384-dense',ref='native-unified-h4-bands2-batch-v13')
profile('native-dynamic-h4-b2-c6-paired-short-v15','native-dynamic-h4-b2-c6-v15','h4-t16384-dense','native-unified-h4-bands2-batch-v13')
