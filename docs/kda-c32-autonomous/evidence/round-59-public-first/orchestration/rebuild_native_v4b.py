from pathlib import Path
import json,subprocess,shutil,hashlib,os
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';build=s/'build';out=b/'native-public-parent-build-v4b';assert not out.exists();out.mkdir();backup=out/'previous-stamps';backup.mkdir();prior=json.loads((b/'native-public-parent-build-v2/build-proof.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
if (b/'native-public-parent-build-v4/fla_npu_linux-aarch64.run').exists():
 old=b/'native-public-parent-build-v4/fla_npu_linux-aarch64.run';(b/'native-public-parent-build-v4/not-accepted.json').write_text(json.dumps(dict(reason='CMake package reused source-copy and binary .done stamps; seven object SHAs still old, no NPU used',run_sha256=sha(old)),indent=2)+'\n')
stamps=[];targets=[]
for c in prior['configs']:
 op=Path(c['binary']).parent.name;targets.append(op+'_ascend910_93')
 for p in [build/'binary/ascend910_93/src'/op/(op+'_ascend910_93_src_copy.done'),build/'binary/ascend910_93/gen'/(op+'_ascend910_93_0.done')]:
  assert p.is_file() and p.resolve().is_relative_to(build.resolve());dst=backup/p.name;assert not dst.exists();p.rename(dst);stamps.append(dict(original=str(p),saved=str(dst)))
(out/'stamp-invalidation.json').write_text(json.dumps(stamps,indent=2)+'\n')
env=dict(os.environ,PATH=str(b/'venv/bin')+':'+os.environ['PATH']);args=['cmake','--build',str(build),'--target',*targets,'-j8'];print('START',len(targets),'actual binary targets',flush=True)
with (b/'artifacts/native-public-parent-binary-v4b.log').open('w') as f:subprocess.run(args,cwd=s,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
proof=[]
for c in prior['configs']:
 p=Path(c['binary']);op=p.parent.name;copied=build/'binary/ascend910_93/src'/op/'op_kernel'/(op+'.cpp');assert b'GetUserWorkspace' in copied.read_bytes();assert sha(p)!=c['object_sha256'];proof.append(dict(config=c['config'],operator=c['operator'],binary=str(p),sha256=sha(p),prior_sha256=c['object_sha256'],source_cpp_sha256=sha(copied)))
with (b/'artifacts/native-public-parent-package-v4b.log').open('w') as f:subprocess.run(['cmake','--build',str(build),'--target','package','-j8'],cwd=s,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
run=build/'fla_npu_linux-aarch64.run';assert run.is_file();shutil.copyfile(run,out/run.name)
r=dict(scope='all seven actually recompiled after source-copy/binary stamp invalidation; no NPU yet',run=str(out/run.name),sha256=sha(out/run.name),bytes=run.stat().st_size,objects=proof)
(out/'build-proof.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
