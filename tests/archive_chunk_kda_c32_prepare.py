"""Collect this private G1 experiment and actual loaded objects without installation."""
import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root.resolve()
recompiled={}
for original,rebuild,count in (('build-v1','rebuild-v3',32),('selected-ab-v1','selected-rebuild-v3',10)):
    paths=list((root/original).rglob('*.o'));assert len(paths)==count
    for path in paths:
        second=root/rebuild/path.relative_to(root/original)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest==hashlib.sha256(second.read_bytes()).hexdigest(),path
        recompiled[str(path.relative_to(root))]=digest
(root/'recompiled-object-receipt.json').write_text(json.dumps(recompiled,indent=2))
precision=root/'precision-original';precision.mkdir(exist_ok=True)
for path in Path('/data/codex-kda-c32-bridge-20261204/delta-accuracy-full-v1').glob('h*.json'):
    shutil.copyfile(path,precision/path.name)
shutil.copyfile('/data/codex-kda-c32-supply-20261204/c64-manifest-reference.json',root/'c64-manifest-reference.json')
names=['build-v1','selected-ab-v1','trace-old','trace-ab','ab-production-v1','rebuild-v3','selected-rebuild-v3',
       'short-v1','full-v1','reverse-v1','selected-short-v1','eight-v2','eight-v3','eight-h8-v4',
       'confirmation-v1','confirmation-v2','service-trace-old-v1','service-trace-ab-v1','service-trace-ab-v2','service-trace-ab-v3',
       'sim-old-v1','sim-ab-v1','precision-original']
receipt_dir=root/'loaded-objects';receipt_dir.mkdir(exist_ok=True);objects={}
def visit(value):
    if isinstance(value,dict):
        if {'path','sha256'}<=value.keys():
            path=Path(value['path'])
            if not path.is_absolute():
                local=root/path
                # Historical precision receipts resolve relative to their exact
                # bridge experiment, never by searching for a matching filename.
                path=local if local.is_file() else Path('/data/codex-kda-c32-bridge-20261204')/path
            assert path.is_file(),path
            digest=hashlib.sha256(path.read_bytes()).hexdigest();assert digest==value['sha256'],path
            destination=receipt_dir/(digest+path.suffix)
            if not destination.exists():shutil.copyfile(path,destination)
            objects[str(path)]=dict(sha256=digest,archive_path=str(destination.relative_to(root)))
        for item in value.values():visit(item)
    elif isinstance(value,list):
        for item in value:visit(item)
for name in names:
    if (root/name).is_dir():
        for path in (root/name).rglob('*.json'):
            if 'OPPROF_' in str(path) or '/all-cases/' in str(path):continue
            visit(json.loads(path.read_text()))
(root/'loaded-object-manifest.json').write_text(json.dumps(objects,indent=2))
extras=[x for x in root.iterdir() if x.is_file() and (x.suffix in ('.log','.json','.txt') or x.name.startswith('source-'))]
with tarfile.open(root/'g1-evidence-v3.tar.gz','w:gz') as archive:
    for path in [*(root/x for x in names if (root/x).exists()),receipt_dir,*extras]:
        archive.add(path,arcname=path.name)
archive=root/'g1-evidence-v3.tar.gz'
(root/'g1-evidence-v3.sha256').write_text(hashlib.sha256(archive.read_bytes()).hexdigest()+'  '+archive.name+'\n')
print('archived actual objects',len(objects),'bytes',archive.stat().st_size)
