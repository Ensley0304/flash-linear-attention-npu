from pathlib import Path
import json,subprocess,sys
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');source=b/'source';log=b/'artifacts/native-opp-h4-short-build-v1.log';assert not log.exists()
command=['bash','build.sh','--pkg','--soc=ascend910_93','--vendor_name=fla_npu','--ops=kda_c32_h4_dense_short','-j8']
print('START',json.dumps(command),flush=True)
with log.open('w') as f:result=subprocess.run(command,cwd=source,stdout=f,stderr=subprocess.STDOUT)
print('END',result.returncode,'log',log,flush=True)
lines=log.read_text(errors='replace').splitlines()
if result.returncode:
 errors=[line for line in lines if any(word in line for word in ['error:','CMake Error','FAILED','No such file','not found'])]
 print('\n'.join(errors[:20]),flush=True)
print('\n'.join(lines[-10:]),flush=True)
sys.exit(result.returncode)
