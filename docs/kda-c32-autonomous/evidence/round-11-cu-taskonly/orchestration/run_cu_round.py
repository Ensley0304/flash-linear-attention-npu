from pathlib import Path
import os,subprocess,sys
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='14'
jobs=[('native-unified-h8-dense-chunk21-v10','h8-t16384-dense',['--diagnostic-tokens','672','--repeat','1','--reference-map-build',str(b/'native-resident-h8-packed-v6'),'--expect-reference-uint8']),
 ('native-unified-h8-cu-odd-v10','h8-t16384-varlen',['--diagnostic-tokens','224','--diagnostic-cu','0,32,96,224','--repeat','1']),
 ('native-unified-h8-varlen-short-v10','h8-t16384-varlen',[])]
for name,case,extra in jobs:
 log=b/'artifacts'/(name+'.log');assert not log.exists()
 cmd=[sys.executable,str(b/'source/scripts/kda_c32_autonomous/validate_state_map.py'),'--build',str(b/'native-unified-v10'),'--baseline-build',str(b/'baseline-build'),'--case',case,'--card','7','--chip','0','--host-poison','--wait-idle-seconds','600','--output',str(b/name),'--dump-context',str(tmp/(name+'.pt')),*extra]
 print('START',name,flush=True)
 with log.open('w') as f:r=subprocess.run(cmd,cwd=b/'source',stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 if r.returncode:raise RuntimeError(f'{name}: see {log}')
