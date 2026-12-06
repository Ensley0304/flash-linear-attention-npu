from pathlib import Path
import hashlib,json,tarfile,shutil,datetime,csv,io,gzip
base=Path('/data/codex-kda-c32-autonomous-a3-20261205')
root=base/'native-public-eight-v1';art=base/'artifacts'
summary=json.loads((root/'eight-summary.json').read_text())
assert summary['all_eight'] and summary['all_original_attention_pass']
assert shutil.disk_usage(base).free>=16*1024**3
files=sorted(p for p in root.rglob('*') if p.is_file())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
archive_files={'public-eight/'+str(p.relative_to(root)):p for p in files}
for row in summary['rows']:
 r=json.loads((root/row['case']/'accuracy/result.json').read_text())
 context=Path(r['context_path']);assert sha(context)==r['context_sha256']
 archive_files['original-contexts/'+row['case']+'/context.pt']=context
for rel in ('tests/atk/chunk_kda_fwd/executor_chunk_kda_fwd.py','tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json','tests/kda_mixed_tolerance.py','tests/c32_profile_guard.py','scripts/kda_c32_autonomous/selected_contract.py','docs/kda-c32-autonomous/cases.json'):
 archive_files['source/'+rel]=base/'source'/rel
archive_files['package/fla_npu_linux-aarch64.run']=base/'native-public-parent-build-v4b/fla_npu_linux-aarch64.run'
wheel=next((base/'native-wheel-dist-v4').glob('*.whl'));archive_files['package/'+wheel.name]=wheel
manifest={name:dict(bytes=p.stat().st_size,sha256=sha(p)) for name,p in archive_files.items()}
report=dict(scope=summary['scope'],created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),remote_root=str(root),files=manifest,
 package_run_sha256=sha(base/'native-public-parent-build-v4b/fla_npu_linux-aarch64.run'),
 wheel_sha256=sha(next((base/'native-wheel-dist-v4').glob('*.whl'))),
 original_reference_sources={str(p.relative_to(base/'source')):sha(p) for p in [base/'source/tests/atk/chunk_kda_fwd/executor_chunk_kda_fwd.py',base/'source/tests/kda_mixed_tolerance.py',base/'source/tests/c32_profile_guard.py']})
assert report['package_run_sha256']=='9e94ac15eeced584fae0208faca46601e401fc69bee007ede1e701a0d7be2e66'
assert report['wheel_sha256']=='30862fc1bc9a690944e15bee3fcfc4db1e8564d7912469d53fe4de6aebb793f1'
mp=art/'round60-public-file-manifest.json';assert not mp.exists();mp.write_text(json.dumps(report,indent=2)+'\n')
archive=art/'round60-public-eight-full-evidence.tar.gz';assert not archive.exists()
with tarfile.open(archive,'w:gz',compresslevel=3) as t:
 for name,p in archive_files.items():t.add(p,arcname=name,recursive=False)
 t.add(mp,arcname='file-manifest.json',recursive=False)
verified={}
with gzip.open(archive,'rb') as z:
 with tarfile.open(fileobj=z,mode='r|') as t:
  for m in t:
   assert m.isfile();h=hashlib.sha256();stream=t.extractfile(m)
   for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
   if m.name=='file-manifest.json':assert h.hexdigest()==sha(mp)
   else:
    assert m.size==manifest[m.name]['bytes'] and h.hexdigest()==manifest[m.name]['sha256'];verified[m.name]=True
 while z.read(1<<20):pass # consume padding and validate the gzip trailer too
assert set(verified)==set(manifest)
receipt=dict(full_archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),source_files=len(archive_files),original_input_contexts_embedded=True,gzip_end_verified=True,all_members_readback_sha_verified=True,all_eight=True,all_original_attention_pass=True,all_at_least_1p8=summary['all_at_least_1p8'])
rp=art/'round60-public-archive.json';rp.write_text(json.dumps(receipt,indent=2)+'\n')
metadata=art/'round60-public-metadata-v1.tar.gz';assert not metadata.exists()
chosen=[p for p in files if p.suffix in ('.json','.csv','.py','.sh','.log') or p.name.endswith('.occupancy.txt')]
with tarfile.open(metadata,'w:gz') as t:
 for p in chosen:t.add(p,arcname='public-eight/'+str(p.relative_to(root)),recursive=False)
 for p in (mp,rp):t.add(p,arcname='artifacts/'+p.name,recursive=False)
meta=dict(path=str(metadata),bytes=metadata.stat().st_size,sha256=sha(metadata),files=len(chosen)+2)
(art/'round60-public-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps(dict(full=receipt,metadata=meta)),flush=True)
