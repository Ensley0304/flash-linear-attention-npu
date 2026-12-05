from pathlib import Path
import os,subprocess,sys
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');source=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='14'
common=['--baseline-build',str(b/'baseline-build'),'--case','h8-t16384-dense','--card','7','--chip','0','--host-poison']
def run(name,script,args,required=True):
 log=b/'artifacts'/(name+'.log');assert not log.exists(),f'preserve {log}'
 print('START',name,flush=True)
 with log.open('w') as f:r=subprocess.run([sys.executable,str(source/'scripts/kda_c32_autonomous'/script),*common,*args],cwd=source,stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 if r.returncode and required:raise RuntimeError(f'{name}: {log}')
def profile(name,build):
 return run(name,'profile_state_map.py',['--build',str(b/build),'--reference-map-build',str(b/'native-resident-h8-packed-v6'),'--output',str(b/name),'--profile-dir',str(tmp/('profile-'+name))],False)
def validate(name,tokens=None):
 args=['--build',str(b/'native-resident-h8-vpack-v9'),'--reference-map-build',str(b/'native-resident-h8-packed-v6'),'--expect-reference-uint8','--output',str(b/name),'--wait-idle-seconds','600','--dump-context',str(tmp/(name+'.pt'))]
 if tokens:args+=['--diagnostic-tokens',str(tokens),'--repeat','1']
 return run(name,'validate_state_map.py',args)
profile('native-pair-bands2-wave-paired-h8-short-v3','native-pair-h8-bands2-wave-v3')
validate('native-resident-h8-vpack-chunk21-v9',672)
validate('native-resident-h8-vpack-short-v9')
profile('native-resident-vpack-paired-h8-short-v9','native-resident-h8-vpack-v9')
