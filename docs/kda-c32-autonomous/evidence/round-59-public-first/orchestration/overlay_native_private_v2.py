from pathlib import Path
import subprocess,json,os,hashlib
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');py=b/'native-public-venv-v2/bin/python';root=b/'native-public-python-v2';package=root/'fla_npu';assert package.is_dir();name='fla_npu_overlay_kda_native_v2';assert not (package/'opp/vendors'/name).exists()
env=dict(os.environ,PYTHONPATH=str(root));probe=subprocess.check_output([str(py),'-c','import importlib.util;print(importlib.util.find_spec("fla_npu").origin)'],env=env,cwd=b,text=True).strip();assert probe==str(package/'__init__.py'),probe
cmd=[str(py),'-m','fla_npu.install_opp','--overlay','--source',str(b/'native-cann-opp-v2/vendors/fla_npu_transformer'),'--overlay-name',name]
log=b/'artifacts/native-private-overlay-install-v2.log';assert not log.exists()
with log.open('w') as f:subprocess.run(cmd,env=env,cwd=b,stdout=f,stderr=subprocess.STDOUT,check=True)
source=b/'native-cann-opp-v2/vendors/fla_npu_transformer';dest=package/'opp/vendors'/name
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files={p.relative_to(source).as_posix():sha(p) for p in source.rglob('*') if p.is_file()};assert all((dest/k).is_file() and sha(dest/k)==v for k,v in files.items())
receipt=json.loads((b/'native-public-parent-build-v2/build-proof.json').read_text());checked=[]
for c in receipt['configs']:
 matches=[p for p in dest.rglob('*.o') if sha(p)==c['object_sha256']];assert len(matches)==1,(c['config'],len(matches));checked.append(dict(config=c['config'],installed_object=str(matches[0]),sha256=c['object_sha256']))
old=json.loads((b/'artifacts/native-private-install-v2.json').read_text());assert all(sha(Path(p))==v for p,v in old['shared_critical_sha256'].items())
r=dict(scope='normal original install_opp overlay management in isolated package copy; no NPU executed',command=cmd,package_spec=probe,installed_files_equal_payload=len(files),objects=checked,shared_critical_unchanged=True)
(b/'artifacts/native-private-overlay-v2.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
