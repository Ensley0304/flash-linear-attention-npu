from pathlib import Path
import json,shutil,subprocess,os,hashlib
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');src=Path('/root/a3_fla/lib/python3.12/site-packages/fla_npu');pyroot=b/'native-public-python-v2';target=pyroot/'fla_npu';opp=b/'native-cann-opp-v2';assert not pyroot.exists() and not opp.exists()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
critical=[src/'__init__.py',src/'libfla_npu_stable.so',src/'opp/vendors/fla_npu_transformer/op_api/lib/libcust_opapi.so',src/'opp/vendors/fla_npu_transformer/abi_manifest.json']
before={str(p):digest(p) for p in critical};shutil.copytree(src,target,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
for p in target.rglob('*'):
 if p.is_symlink():assert p.resolve().is_relative_to(target.resolve()),str(p)
log=b/'artifacts/native-cann-opp-install-v2.log';assert not log.exists()
with log.open('w') as f:
 subprocess.run(['bash','install.sh','--cann','--install-path='+str(opp),'--quiet'],cwd=b/'native-public-payload-v2',stdout=f,stderr=subprocess.STDOUT,check=True)
assert all(digest(Path(p))==sha for p,sha in before.items())
source=b/'native-public-payload-v2/packages/vendors/fla_npu_transformer';dest=opp/'vendors/fla_npu_transformer';sources={p.relative_to(source).as_posix():digest(p) for p in source.rglob('*') if p.is_file()}
assert all((dest/name).is_file() and digest(dest/name)==sha for name,sha in sources.items())
r=dict(scope='private copy and original CANN install.sh, no shared wheel or CANN writes',python_package=str(target),opp=str(dest),shared_critical_sha256=before,shared_critical_unchanged=True,installed_regular_files_equal_payload=len(sources),run_sha256='1596c5241a150d79ef08be13fcdad50fbb4a9cfea457c8c64b4a0cbd168bbdb6')
(b/'artifacts/native-private-install-v2.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
env=dict(os.environ,PYTHONPATH=str(pyroot));cmd=[str(b/'venv/bin/python'),'-m','fla_npu.install_opp','--help'];r=subprocess.run(cmd,env=env,cwd=b,capture_output=True,text=True);print('HELP_EXIT',r.returncode);print(r.stdout[-4000:]);print(r.stderr[-1200:])
