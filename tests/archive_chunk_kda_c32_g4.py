"""Private G4 archive: immutable measured objects, source and raw receipts."""
import argparse,hashlib,json,shutil,tarfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--platform',choices=('a3','a2'),required=True)
a=p.parse_args();root=a.root.resolve();sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
if a.platform=='a3':
 names=['a-v1','b-v1','a-rebuild-final','b-rebuild-final','control-v3','component-v3',
  'a-trace-v5','b-trace-v5','control-trace-v5','a-score-v1','b-score-v1','control-score-v1',
  'a-short-v1','b-short-v2','a-eight-v1','a-eight-v2','b-eight-v2','a-reverse-v3',
  'a-small-confirm-v3','a-fp64-v2','b-fp64-v2','a-var-init-v2','b-var-init-v2','component-check-v3',
  'a-natural-long-v5','b-natural-long-v5','control-natural-long-v5','control-natural-short-v2',
  'a-natural-long-v4','b-natural-long-v4','control-natural-long-v4','a-natural-long-v2','b-natural-long-v2',
  'a-perturb-v7','b-perturb-v7','control-perturb-v7','a-score-check-v3','b-score-check-v3','disasm-v3',
  'b-short-v1','a-natural-long-v3','a-perturb-v6']
 rebuilt={}
 for side in ('a','b'):
  files=list((root/(side+'-v1')).rglob('*.o'));assert len(files)==30
  for f in files:
   other=root/(side+'-rebuild-final')/f.relative_to(root/(side+'-v1'))
   assert sha(f)==sha(other),f
   rebuilt[str(f.relative_to(root))]=sha(f)
 (root/'recompile-receipt.json').write_text(json.dumps(rebuilt,indent=2))
else:
 names=['a-v1','b-v1','a-score-v1','b-score-v1','control-score-v1','component-v4',
  'a-score-check-v2','b-score-check-v2','component-check-v4']
objects={};dest=root/'objects-by-sha';dest.mkdir(exist_ok=True)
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
for name in names:
 for f in (root/name).rglob('*.json'):
  if 'OPPROF_' not in str(f) and '/all-cases/' not in str(f):visit(json.loads(f.read_text()))
# The host ABI shim is not a kernel and appears as a separate string receipt.
shim=root/'old/libreplay_acl.so' if a.platform=='a2' else Path('/data/codex-kda-c32-bulk-l0-20261204/replay-sync-build/libreplay_acl.so')
if shim.exists():visit(dict(path=str(shim),sha256=sha(shim)))
(root/'object-manifest.json').write_text(json.dumps(objects,indent=2))
extras=[f for f in root.iterdir() if f.is_file() and (f.suffix in ('.json','.log','.txt','.sh') or f.name.startswith('source-'))]
output=root/('g4-'+a.platform+'-evidence-final.tar.gz')
with tarfile.open(output,'w:gz') as t:
 for f in [*(root/n for n in names if (root/n).exists()),dest,*extras]:t.add(f,arcname=f.name)
output.with_suffix('.sha256').write_text(sha(output)+'  '+output.name+'\n')
print(a.platform,len(objects),'loaded identities;',output.stat().st_size,'bytes;',sha(output))
