from pathlib import Path
import subprocess,os,json,hashlib
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';build=b/'native-wheel-build-v4';out=b/'native-wheel-dist-v4';assert not build.exists() and not out.exists();out.mkdir()
run=b/'native-public-parent-build-v4b/fla_npu_linux-aarch64.run';proof=json.loads((run.parent/'build-proof.json').read_text());assert hashlib.sha256(run.read_bytes()).hexdigest()==proof['sha256']
args=[str(b/'native-public-venv-v2/bin/python'),str(s/'setup.py'),'build','--build-base',str(build),'build_py','--opp-run',str(run),'bdist_wheel','--dist-dir',str(out)]
env=dict(os.environ,FLA_NPU_SOC='ascend910_93',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
(b/'artifacts/native-wheel-v4-command.json').write_text(json.dumps(dict(command=args,run_sha256=hashlib.sha256(run.read_bytes()).hexdigest(),source_python_sha256=hashlib.sha256((s/'torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py').read_bytes()).hexdigest()),indent=2)+'\n')
with (b/'artifacts/native-wheel-build-v4.log').open('w') as f:subprocess.run(args,cwd=s,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
ws=list(out.glob('*.whl'));assert len(ws)==1;w=ws[0];r=dict(path=str(w),bytes=w.stat().st_size,sha256=hashlib.sha256(w.read_bytes()).hexdigest(),scope='normal root setup.py build with frozen prebuilt run; fresh canonical Python and Stable launcher, not NPU accepted')
(b/'artifacts/native-wheel-v4.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
