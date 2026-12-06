from pathlib import Path
import json,subprocess,sys
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');source=b/'source';log=b/'artifacts/native-public-parent-build-v1.log';assert not log.exists()
command=['bash','build.sh','--pkg','--soc=ascend910_93','--vendor_name=fla_npu','--ops=chunk_kda_fwd','-j8']
(b/'artifacts/native-public-parent-build-v1-command.json').write_text(json.dumps(dict(command=command,scope='CPU-only normal public parent build; ABI gate preserved; no installation/NPU experiment; frozen final-candidates-v1 untouched'),indent=2)+'\n')
print('START',json.dumps(command),flush=True)
with log.open('w') as f:r=subprocess.run(command,cwd=source,stdout=f,stderr=subprocess.STDOUT)
print('END',r.returncode,'log',log,flush=True);lines=log.read_text(errors='replace').splitlines()
if r.returncode:print('\n'.join(x for x in lines if any(z in x for z in ['error:','CMake Error','RuntimeError:']))[:4500],flush=True)
print('\n'.join(lines[-10:]),flush=True);sys.exit(r.returncode)
