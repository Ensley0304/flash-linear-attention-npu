from pathlib import Path
import hashlib,json,subprocess,sys
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');source=b/'source';log=b/'artifacts/native-public-parent-build-v2.log';assert not log.exists()
api=source/'fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_host/op_api'
command=['cmake','--build',str(source/'build'),'--target','package','-j8']
receipt=dict(command=command,scope='incremental host-only structured-error reporting update; kernel math and seven explicit keys unchanged; CPU-only, no installation',sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [api/'chunk_kda_fwd_fused.cpp',api/'chunk_kda_c32_native.cpp']})
(b/'artifacts/native-public-parent-build-v2-command.json').write_text(json.dumps(receipt,indent=2)+'\n');print('START',json.dumps(receipt),flush=True)
with log.open('w') as f:r=subprocess.run(command,cwd=source,stdout=f,stderr=subprocess.STDOUT)
print('END',r.returncode,flush=True);lines=log.read_text(errors='replace').splitlines()
if r.returncode:print('\n'.join(x for x in lines if 'error:' in x or 'CMake Error' in x)[:4000],flush=True)
print('\n'.join(lines[-8:]),flush=True);sys.exit(r.returncode)
