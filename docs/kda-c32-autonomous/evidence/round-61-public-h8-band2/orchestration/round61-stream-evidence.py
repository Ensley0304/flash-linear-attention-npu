from pathlib import Path
import hashlib,json,tarfile,sys,shutil
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';art=b/'artifacts';root=b/'native-public-eight-v5'
summary=json.loads((root/'eight-summary.json').read_text());assert summary['all_eight'] and summary['all_original_attention_pass'] and summary['all_at_least_1p8']
files={}
def add(prefix,path):
 path=Path(path)
 if path.is_file():
  assert prefix not in files;files[prefix]=path
 else:
  for p in sorted(path.rglob('*')):
   if p.is_file():
    name=prefix+'/'+str(p.relative_to(path));assert name not in files;files[name]=p

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()
add('public-eight',root);add('first-H8',b/'native-public-h8-first-v5')
for name in ('native-public-port-h8-v5','native-public-parent-build-v5','native-public-parent-build-v5b','native-public-parent-build-v5c','native-public-package-v5'):
 add('build/'+name,b/name)
package=json.loads((b/'native-public-package-v5/package-proof.json').read_text());add('package/'+Path(package['wheel']).name,package['wheel'])
assert sha(package['wheel'])==package['wheel_sha256'] and sha(package['run'])==package['run_sha256']
proof=json.loads((b/'native-public-parent-build-v5c/build-proof.json').read_text())
for rel,expected in proof['source_sha256'].items():
 assert sha(s/rel)==expected;add('source/'+rel,s/rel)
for rel in ('scripts/kda_c32_autonomous/selected_contract.py','scripts/kda_c32_autonomous/native_adapter_specs.json','scripts/kda_c32_autonomous/generate_native_adapters.py','scripts/kda_c32_autonomous/build_public_h8_band2.py','scripts/kda_c32_autonomous/validate_public_native.py','scripts/kda_c32_autonomous/run_public_eight.py','scripts/kda_c32_autonomous/public_g5_control.py','tests/atk/chunk_kda_fwd/executor_chunk_kda_fwd.py','tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json','tests/c32_profile_guard.py','tests/kda_mixed_tolerance.py','docs/kda-c32-autonomous/cases.json'):
 add('source/'+rel,s/rel) if 'source/'+rel not in files else None
baseline=b/'baseline-build';receipt=json.loads((baseline/'selected-build.json').read_text());add('historical-G5/selected-build.json',baseline/'selected-build.json')
add('historical-G5/'+receipt['shim']['file'],baseline/receipt['shim']['file'])
for row in receipt['objects']:
 if row['mode']=='full':
  path=baseline/row['file'];assert sha(path)==row['sha256']
  if 'historical-G5/'+row['file'] not in files:add('historical-G5/'+row['file'],path)
if (baseline/'sources').is_dir():add('historical-G5/sources',baseline/'sources')
for name in ('round61-apply-port.py','round61-package-v5.py','round61-compare-wheels.py','round61-stream-evidence.py'):
 add('orchestration/'+name,art/name)
dependencies=[]
for row in summary['rows']:
 r=json.loads((root/row['case']/'accuracy/result.json').read_text());context=Path(r['context_path']);assert sha(context)==r['context_sha256']
 dependencies.append(dict(case=row['case'],context=str(context),context_sha256=r['context_sha256'],input_storage_sha256=r['input_sha256']))
manifest=dict(scope='incremental formal H8 B2 and fresh public eight plus exact G5; input contexts referenced, not duplicated',
 files={name:dict(remote_path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for name,p in files.items()},
 input_contexts=dependencies,input_contexts_embedded=False,
 input_archive=dict(path='/data/codex-kda-c32-peak-a3-20261206/artifacts/round58-fresh-eight-full-evidence-v1.tar.gz',
  sha256='bebf9821e94b5b5a6b2e12288d0f344692a10d09ff8ba38500b4bf4628d7cde7'),
 baseline_public_archive=dict(path=str(art/'round60-public-eight-full-evidence.tar.gz'),sha256='9e5e45f04c96aef9d80f05b60dfec15f5c4cf1908d6be4e45ec3fc3b848d58a7'))
mp=art/'round61-stream-file-manifest.json';assert not mp.exists();mp.write_text(json.dumps(manifest,indent=2)+'\n')
# Do not create the multi-GiB archive on the near-full remote filesystem.
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz',compresslevel=3) as t:
 t.add(mp,arcname='file-manifest.json',recursive=False)
 for name,p in files.items():t.add(p,arcname=name,recursive=False)
meta=art/'round61-public-metadata.tar.gz';assert not meta.exists()
with tarfile.open(meta,'w:gz') as t:
 t.add(mp,arcname='artifacts/file-manifest.json',recursive=False)
 for name,p in files.items():
  if p.suffix in ('.json','.csv','.py','.sh','.log','.cpp','.h','.inc') or p.name.endswith('.occupancy.txt'):
   t.add(p,arcname=name,recursive=False)
(art/'round61-stream-complete.json').write_text(json.dumps(dict(source_files=len(files),source_bytes=sum(p.stat().st_size for p in files.values()),
 remote_full_archive_created=False,metadata=str(meta),metadata_sha256=sha(meta),metadata_bytes=meta.stat().st_size),indent=2)+'\n')
