from pathlib import Path
import hashlib,subprocess,json,tarfile,shutil,os
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();backup=b/'native-public-parent-build-v2/pre-user-workspace-objects';backup.mkdir(exist_ok=True)
prior=json.loads((b/'native-public-parent-build-v2/build-proof.json').read_text())
for row in prior['configs']:
 p=Path(row['binary']);assert sha(p)==row['object_sha256'];shutil.copyfile(p,backup/(row['config']+'.o'))
manifest=json.loads(Path('/tmp/workspace_user_v4.json').read_text());assert all((hashlib.sha256((s/k).read_text().split("        yield base/'README.md'")[0].encode()).hexdigest()==v['before_kernel_prefix_lf']) if 'before_kernel_prefix_lf' in v else (hashlib.sha256((s/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==v['before_lf']) for k,v in manifest.items())
for k,v in manifest.items():v['actual_remote_before_sha256']=sha(s/k)
shutil.copyfile(s/'scripts/kda_c32_autonomous/generate_native_adapters.py',b/'artifacts/generator-remote-before-workspace-v4.py')
with tarfile.open('/tmp/workspace_user_v4.tar.gz') as tf:
 assert all(not m.name.startswith('/') and '..' not in Path(m.name).parts for m in tf.getmembers());tf.extractall(s,filter='data')
assert all(sha(s/k)==v['after'] for k,v in manifest.items())
log=b/'artifacts/native-public-parent-build-v4.log';assert not log.exists();print('START normal CMake package rebuild, fresh user workspace entry',flush=True)
with log.open('w') as f:subprocess.run(['cmake','--build',str(s/'build'),'--target','package','-j8'],cwd=s,stdout=f,stderr=subprocess.STDOUT,check=True)
out=b/'native-public-parent-build-v4';assert not out.exists();out.mkdir();run=s/'build_out/fla_npu_linux-aarch64.run'
if not run.exists():run=s/'build/fla_npu_linux-aarch64.run'
assert run.is_file();shutil.copyfile(run,out/run.name)
proof=[]
for row in prior['configs']:
 p=Path(row['binary']);proof.append(dict(config=row['config'],operator=row['operator'],binary=str(p),sha256=sha(p),old_sha256=row['object_sha256']))
assert all(x['sha256']!=x['old_sha256'] for x in proof),'kernel entries must actually recompile after pointer change'
r=dict(scope='normal CANN package with GetUserWorkspace in all seven generated entries; no NPU yet',run=str(out/run.name),sha256=sha(out/run.name),bytes=run.stat().st_size,objects=proof,source_delta=manifest)
(out/'build-proof.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
