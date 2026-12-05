from pathlib import Path
import os,subprocess,sys
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='14'
def run(name,script,case,extra,required=True):
 log=b/'artifacts'/(name+'.log');assert not log.exists()
 cmd=[sys.executable,str(s/'scripts/kda_c32_autonomous'/script),'--baseline-build',str(b/'baseline-build'),'--case',case,'--card','7','--chip','0','--host-poison','--output',str(b/name),*extra]
 print('START',name,flush=True)
 with log.open('w') as f:r=subprocess.run(cmd,cwd=s,stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 if r.returncode and required:raise RuntimeError(f'{name}: {log}')
def profile(name,build,case,ref=None):
 args=['--build',str(b/build),'--profile-dir',str(tmp/('profile-'+name))]
 if ref:args+=['--reference-map-build',str(b/ref)]
 run(name,'profile_state_map.py',case,args,False)
def validate(name,build,case,extra=[]):
 run(name,'validate_state_map.py',case,['--build',str(b/build),'--reference-map-build',str(b/'native-unified-v10'),'--expect-reference-uint8','--wait-idle-seconds','600','--dump-context',str(tmp/(name+'.pt')),*extra])
profile('native-unified-taskonly-h4-t16384-varlen-v10-r2','native-unified-v10','h4-t16384-varlen')
validate('native-bands2-h4-short-v12','native-unified-bands2-v12','h4-t16384-dense')
profile('native-bands2-paired-h4-short-v12','native-unified-bands2-v12','h4-t16384-dense','native-unified-v10')
validate('native-singlefree-h8-short-v11','native-unified-singlefree-v11','h8-t16384-dense')
profile('native-singlefree-paired-h8-short-v11','native-unified-singlefree-v11','h8-t16384-dense','native-unified-v10')
validate('native-singlefree-h8-cu-odd-v11','native-unified-singlefree-v11','h8-t16384-varlen',['--diagnostic-tokens','224','--diagnostic-cu','0,32,96,224','--repeat','1'])
