from pathlib import Path
import hashlib,json,shutil,subprocess,sys
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');source=b/'source';build=source/'build';log=b/'artifacts/native-opp-h4-short-build-v4.log';assert not log.exists()
name='kda_c32_h4_dense_short';canonical=source/'fla/ops/ascendc/kda'/name/'op_kernel'/(name+'.cpp')
copied=build/'binary/ascend910_93/src'/name/'op_kernel'/(name+'.cpp');assert copied.is_file();shutil.copyfile(canonical,copied)
stops=list(build.rglob('compile_stop.flag'));saved=b/'artifacts/native-opp-v4-saved-stop-flags';saved.mkdir()
for i,p in enumerate(stops):
 assert p.resolve().is_relative_to(build.resolve());shutil.move(p,saved/(str(i)+'-'+p.name))
command=['cmake','--build',str(build),'--target','package','-j8'];receipt=dict(command=command,scope='incremental CANN build; canonical thin entry recopied after standard source-copy .done; no math/source/baseline object change',source_sha256=hashlib.sha256(canonical.read_bytes()).hexdigest(),copied_sha256=hashlib.sha256(copied.read_bytes()).hexdigest(),moved_stop_flags=[str(p) for p in stops])
(b/'artifacts/native-opp-h4-short-build-v4-command.json').write_text(json.dumps(receipt,indent=2)+'\n');print('START',json.dumps(receipt),flush=True)
with log.open('w') as f:r=subprocess.run(command,cwd=source,stdout=f,stderr=subprocess.STDOUT)
print('END',r.returncode,flush=True);lines=log.read_text(errors='replace').splitlines()
if r.returncode:print('\n'.join(x for x in lines if 'error:' in x or 'CMake Error' in x)[:3000],flush=True)
print('\n'.join(lines[-8:]),flush=True);sys.exit(r.returncode)
