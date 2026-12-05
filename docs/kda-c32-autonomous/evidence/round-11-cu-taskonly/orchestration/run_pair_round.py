from pathlib import Path
import json,os,subprocess,sys,hashlib
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');source=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='14'
common=['--baseline-build',str(b/'baseline-build'),'--case','h8-t16384-dense','--card','7','--chip','0','--host-poison']
def run(name,script,arguments,required=True):
 log=b/'artifacts'/(name+'.log');assert not log.exists(),f'preserve existing log {log}'
 cmd=[sys.executable,str(source/'scripts/kda_c32_autonomous'/script),*common,*arguments]
 print('START',name,flush=True)
 with log.open('w') as f:r=subprocess.run(cmd,cwd=source,stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 if r.returncode and required:raise RuntimeError(f'{name}: see {log}')
 return r.returncode
def profile(name,build,ref):
 return run(name,'profile_state_map.py',['--build',str(b/build),'--reference-map-build',str(b/ref),'--output',str(b/name),'--profile-dir',str(tmp/('profile-'+name))],False)
def validate(name,build,ref,tokens=None):
 args=['--build',str(b/build),'--reference-map-build',str(b/ref),'--expect-reference-uint8','--output',str(b/name),'--wait-idle-seconds','600','--dump-context',str(tmp/(name+'.pt'))]
 if tokens:args+=['--diagnostic-tokens',str(tokens),'--repeat','1']
 return run(name,'validate_state_map.py',args)
profile('native-pair-paired-h8-short-v1','native-pair-h8-v1','native-resident-h8-packed-v6')
validate('native-pair-h8-wave-chunk21-v2','native-pair-h8-wave-v2','native-pair-h8-v1',672)
validate('native-pair-h8-wave-short-v2','native-pair-h8-wave-v2','native-pair-h8-v1')
profile('native-pair-wave-paired-h8-short-v2','native-pair-h8-wave-v2','native-resident-h8-packed-v6')
common[common.index('--case')+1]='h4-t16384-dense'
validate('native-pair-h4-short-v1','native-pair-h4-v1','native-resident-v2')
