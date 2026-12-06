from pathlib import Path
import tarfile,hashlib,json,gzip
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');root=b/'native-public-fallback-disable-v1';art=b/'artifacts'
files=sorted(p for p in root.rglob('*') if p.is_file())
files.append(art/'run_fallback_disable.py')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()
name=lambda p:'fallback/'+str(p.relative_to(root)) if p.is_relative_to(root) else 'orchestration/'+p.name
manifest={name(p):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
mp=art/'round60-fallback-file-manifest.json';assert not mp.exists();mp.write_text(json.dumps(manifest,indent=2)+'\n')
full=art/'round60-fallback-disable-full.tar.gz';assert not full.exists()
with tarfile.open(full,'w:gz',compresslevel=3) as t:
 for p in files:t.add(p,arcname=name(p),recursive=False)
 t.add(mp,arcname='file-manifest.json',recursive=False)
seen=set()
with gzip.open(full,'rb') as z:
 with tarfile.open(fileobj=z,mode='r|') as t:
  for m in t:
   h=hashlib.sha256();f=t.extractfile(m)
   for block in iter(lambda:f.read(1<<20),b''):h.update(block)
   if m.name=='file-manifest.json':assert h.hexdigest()==sha(mp)
   else:assert manifest[m.name]==dict(bytes=m.size,sha256=h.hexdigest());seen.add(m.name)
 while z.read(1<<20):pass
assert seen==set(manifest)
r=dict(path=str(full),bytes=full.stat().st_size,sha256=sha(full),all_members_readback_sha_verified=True,gzip_end_verified=True,source_files=len(files),input_context_embedded=False,input_context_in_round60_public_full=True)
rp=art/'round60-fallback-archive.json';rp.write_text(json.dumps(r,indent=2)+'\n')
meta=art/'round60-fallback-metadata.tar.gz';assert not meta.exists()
with tarfile.open(meta,'w:gz') as t:
 for p in files:
  if p.suffix in ('.py','.csv','.json','.log') or p.name.endswith('.occupancy.txt'):t.add(p,arcname=name(p),recursive=False)
 for p in (mp,rp):t.add(p,arcname='artifacts/'+p.name,recursive=False)
print(json.dumps(dict(full=r,metadata=dict(path=str(meta),bytes=meta.stat().st_size,sha256=sha(meta)))),flush=True)
