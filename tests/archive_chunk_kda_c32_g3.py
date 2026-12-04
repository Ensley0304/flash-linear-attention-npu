"""Archive private G3 evidence and exact runtime identities, never install OPP."""
import argparse,hashlib,json,shutil,tarfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root.resolve()
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
rebuilt={}
for f in (root/'g3-v1').rglob('*.o'):
 assert sha(f)==sha(root/'rebuild-v3'/f.relative_to(root/'g3-v1')),f
 rebuilt[str(f.relative_to(root))]=sha(f)
assert len(rebuilt)==25
(root/'recompile-receipt.json').write_text(json.dumps(rebuilt,indent=2))
names=('g3-v1','rebuild-v3','trace-v2','delay-solve-v3','delay-corr-v3','control-trace-v2',
 'short-v1','eight-v1','reverse-v2','natural-v2','natural-long-v2','delay-solve-check-v3','delay-corr-check-v3','control-check-v2','var-init-v2')
objects={};directory=root/'objects-by-sha';directory.mkdir(exist_ok=True)
def visit(x):
 if isinstance(x,dict):
  if {'path','sha256'}<=x.keys():
   f=Path(x['path']);f=f if f.is_absolute() else root/f
   assert sha(f)==x['sha256'],f
   dest=directory/(x['sha256']+f.suffix)
   if not dest.exists():shutil.copyfile(f,dest)
   objects[str(f)]=dict(sha256=x['sha256'],archive_path=str(dest.relative_to(root)))
  for v in x.values():visit(v)
 elif isinstance(x,list):
  for v in x:visit(v)
for name in names:
 for f in (root/name).rglob('*.json'):
  if 'OPPROF_' not in str(f) and '/all-cases/' not in str(f):visit(json.loads(f.read_text()))
(root/'object-manifest.json').write_text(json.dumps(objects,indent=2))
extras=[f for f in root.iterdir() if f.is_file() and (f.suffix in ('.json','.log','.txt','.sh') or f.name.startswith('source-'))]
with tarfile.open(root/'g3-evidence-v3.tar.gz','w:gz') as t:
 for f in [*(root/n for n in names),directory,*extras]:t.add(f,arcname=f.name)
f=root/'g3-evidence-v3.tar.gz';(root/'g3-evidence-v3.sha256').write_text(sha(f)+'  '+f.name+'\n')
print('25 exact rebuilds;',len(objects),'loaded identities;',f.stat().st_size,'bytes')
