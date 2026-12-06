from pathlib import Path
import subprocess,os,json,hashlib,zipfile,csv,io,base64,shutil
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';out=b/'native-public-package-v5';assert not out.exists();out.mkdir()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
proof_path=b/'native-public-parent-build-v5c/build-proof.json';proof=json.loads(proof_path.read_text());run=Path(proof['run']);assert sha(run)==proof['sha256'] and proof['six_other_objects_byte_equal']
old=json.loads((b/'artifacts/native-private-install-v2.json').read_text());assert all(sha(p)==v for p,v in old['shared_critical_sha256'].items())
build=b/'native-wheel-build-v5';dist=b/'native-wheel-dist-v5';venv=b/'native-public-venv-v5'
assert not any(p.exists() for p in (build,dist,venv));assert shutil.disk_usage(b).free>=16*1024**3;dist.mkdir()
source_py=s/'torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py';expected_py='73a0fd004f2e858063541b52f14276af9c03ecccec5d2482d13c7b5a44ad38d4';assert sha(source_py)==expected_py
command=[str(b/'native-public-venv-v4/bin/python'),str(s/'setup.py'),'build','--build-base',str(build),'build_py','--opp-run',str(run),'bdist_wheel','--dist-dir',str(dist)]
(out/'build-command.json').write_text(json.dumps(dict(command=command,run_sha256=proof['sha256'],canonical_python_sha256=expected_py),indent=2)+'\n')
env=dict(os.environ,FLA_NPU_SOC='ascend910_93',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
print('BUILD_NORMAL_ROOT_WHEEL_V5',flush=True)
with (out/'build.log').open('w') as f:subprocess.run(command,cwd=s,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1200)
wheels=list(dist.glob('*.whl'));assert len(wheels)==1;wheel=wheels[0]
with zipfile.ZipFile(wheel) as z:
 record=next(n for n in z.namelist() if n.endswith('.dist-info/RECORD'));records=list(csv.reader(io.StringIO(z.read(record).decode())))
 for name,hashed,size in records:
  assert not name.startswith('/') and '..' not in Path(name).parts
  if hashed:
   data=z.read(name);alg,digest=hashed.split('=',1);assert alg=='sha256' and len(data)==int(size) and base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')==digest
 matched=[]
 for cfg in proof['objects']:
  names=[name for name in z.namelist() if name.endswith('.o') and hashlib.sha256(z.read(name)).hexdigest()==cfg['sha256']];assert len(names)==1
  matched.append(dict(config=cfg['config'],wheel_member=names[0],sha256=cfg['sha256'],changed=cfg['changed']))
 pynames=[name for name in z.namelist() if name.endswith('fla_npu/ops/ascendc/_stable.py')];assert len(pynames)==1 and hashlib.sha256(z.read(pynames[0])).hexdigest()==expected_py
subprocess.run([str(b/'venv/bin/python'),'-m','venv','--without-pip',str(venv)],check=True,timeout=60)
site=next((venv/'lib').glob('python*/site-packages'))
roots=[Path('/root/a3_fla/lib/python3.12/site-packages'),b/'venv/lib/python3.12/site-packages',Path('/data/codex-kda-c32-output-lag-20261203/venv-output-lag/lib/python3.12/site-packages')]
(site/'00-native-dependencies.pth').write_text(''.join(str(p)+'\n' for p in roots))
install=[str(b/'venv/bin/python'),'-m','pip','--python',str(venv/'bin/python'),'install','--ignore-installed','--no-index','--no-deps','--no-cache-dir',str(wheel)]
(out/'install-command.json').write_text(json.dumps(dict(command=install,reason='fresh task-only venv; ignore readonly dependency-root metadata, never uninstall shared packages'),indent=2)+'\n')
with (out/'install.log').open('w') as f:subprocess.run(install,cwd=b,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=300)
package=site/'fla_npu';assert package.is_dir();installed=[]
for cfg in proof['objects']:
 candidates=[p for p in package.rglob('*.o') if sha(p)==cfg['sha256']];assert len(candidates)==1
 installed.append(dict(config=cfg['config'],path=str(candidates[0]),sha256=cfg['sha256'],changed=cfg['changed']))
assert sha(package/'ops/ascendc/_stable.py')==expected_py
assert all(sha(p)==v for p,v in old['shared_critical_sha256'].items())
report=dict(scope='normal root setup.py wheel + pip into fresh private v5; no NPU acceptance yet',wheel=str(wheel),wheel_sha256=sha(wheel),wheel_bytes=wheel.stat().st_size,
 run=str(run),run_sha256=proof['sha256'],build_proof_sha256=sha(proof_path),objects=installed,wheel_objects=matched,
 RECORD_hashes_verified=sum(bool(row[1]) for row in records),canonical_python_sha256=expected_py,
 package=str(package),python=str(venv/'bin/python'),shared_critical_unchanged=True,readonly_dependency_roots=[str(p) for p in roots],six_other_objects_byte_equal=True)
(out/'package-proof.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ('wheel','wheel_sha256','wheel_bytes','RECORD_hashes_verified','package','shared_critical_unchanged')}),flush=True)
