"""Archive private G5 exact objects/raw data; omit simulator native tmp_dump."""
import argparse,hashlib,json,shutil,tarfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root.resolve()
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();objects={};dest=root/'objects-by-sha';dest.mkdir(exist_ok=True)
rebuilt={}
for policy in (0,1,2):
 files=list((root/f'p{policy}-v1').rglob('*.o'));assert len(files)==35
 for f in files:
  other=root/f'p{policy}-rebuild-final'/f.relative_to(root/f'p{policy}-v1');assert sha(f)==sha(other),f
  rebuilt[str(f.relative_to(root))]=sha(f)
(root/'recompile-receipt.json').write_text(json.dumps(rebuilt,indent=2))
for f in (root/'source-control-v1').rglob('*.o'):
 other=root/'source-control-rebuild-final'/f.relative_to(root/'source-control-v1');assert sha(f)==sha(other)
 rebuilt[str(f.relative_to(root))]=sha(f)
assert len(rebuilt)==115
(root/'recompile-receipt.json').write_text(json.dumps(rebuilt,indent=2))
def visit(x):
 if isinstance(x,dict):
  if {'path','sha256'}<=x.keys():
   f=Path(x['path']);f=f if f.is_absolute() else root/f
   assert f.is_file() and sha(f)==x['sha256'],f
   target=dest/(x['sha256']+f.suffix)
   if not target.exists():shutil.copyfile(f,target)
   objects[str(f)]=dict(sha256=x['sha256'],archive_path=str(target.relative_to(root)))
  for v in x.values():visit(v)
 elif isinstance(x,list):
  for v in x:visit(v)
names=[f'p{policy}-{suffix}' for policy in (0,1,2) for suffix in ('v1','rebuild-final','trace-v3','trace-v4','reverse-v2','long-trace-v3','long-trace-v4')]
names += [f'p{policy}-{suffix}' for policy in (1,2) for suffix in ('short-v1','var-init-v1','eight-v1','eight-v2','oldcore-v3','score-v1','score-check-v1','confirm-v4')]
names+=['p2-fp64-v4','p2-long-trace-v5','p2-source-control-v5','source-control-v1','source-control-rebuild-final','p0-trace-v1','p0-trace-v2','p1-trace-v2','p2-trace-v2','consumer-v1','consumer-check-v1','consumer-check-v2','sim-consumer4-v1','sim-consumer4-v2','disasm-final']
for name in names:
 for f in (root/name).rglob('*.json'):
  if 'OPPROF_' not in str(f) and '/all-cases/' not in str(f):visit(json.loads(f.read_text()))
shim=Path('/data/codex-kda-c32-bulk-l0-20261204/replay-sync-build/libreplay_acl.so');visit(dict(path=str(shim),sha256=sha(shim)))
(root/'object-manifest.json').write_text(json.dumps(objects,indent=2))
extras=[f for f in root.iterdir() if f.is_file() and (f.suffix in ('.json','.log','.txt','.sh') or f.name.startswith('source-'))]
def include(info):
 # Keep parsed trace/snapshot files, never download simulator native dumps.
 if '/tmp_dump' in info.name:return None
 return info
output=root/'g5-evidence-final.tar.gz'
with tarfile.open(output,'w:gz') as t:
 for f in [*(root/n for n in names if (root/n).exists()),dest,*extras]:t.add(f,arcname=f.name,filter=include)
output.with_suffix('.sha256').write_text(sha(output)+'  '+output.name+'\n')
print('G5 objects',len(objects),'recompiled',len(rebuilt),'archive',output.stat().st_size,sha(output))
