"""Audit diagnostic perturbation separately from uninstrumented G4 timing."""
import argparse,csv,hashlib,json,statistics
from pathlib import Path
from c32_profile_guard import interference
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
read=lambda f:json.loads(f.read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
rows=[]
for side in ('a','b','control'):
 batch=root/(side+'-perturb-v7');stream=[]
 for f in (batch/'all-cases').rglob('op_summary_*.csv'):stream+=list(csv.DictReader(f.open()))
 for f in sorted(batch.glob('h*.json')):
  r=read(f);assert r['g4_output_state_bytewise'] and r['g4_full_stream_bytewise'] and r['g4_trace_ring_suffix_bytewise']
  assert not interference(read(batch/'processes.json'),r['timing_windows'])
  name='chunk_kda_c32_g4_'+r['g4_config']+'_full'
  # These three diagnostics have distinct configs, even though off/on use
  # scoped functions bearing the same entry name. Two correctness +21 tasks.
  tasks=[x for x in stream if x['Op Name']==name];assert len(tasks)==23,(f,len(tasks))
  v=[float(x['Task Duration(us)']) for x in tasks]
  old=v[4:9];new=v[11:16];bracket=v[18:23]
  stat=lambda x:dict(samples_us=x,min_us=min(x),median_us=statistics.median(x),max_us=max(x))
  rows.append(dict(side=side,case=f.stem,off=stat(old),trace=stat(new),off_again=stat(bracket),
   trace_over_off=statistics.median(new)/statistics.median(old),loaded=r['loaded_objects']))
(root/'trace-perturbation-final.json').write_text(json.dumps(rows,indent=2))
# Original C64 loader manifest, actual files checked on the measured server.
manifest=read(Path('/data/codex-kda-c32-supply-20261204/c64-manifest-reference.json'))
files={}
def walk(x):
 if isinstance(x,dict):
  for k,v in x.items():
   if k.startswith('/') and isinstance(v,str) and len(v)==64:files[k]=v
   walk(v)
 elif isinstance(x,list):
  for v in x:walk(v)
walk(manifest)
assert len(files)==120,len(files)
for path,digest in files.items():assert sha(Path(path))==digest,path
(root/'c64-manifest-check-final.json').write_text(json.dumps(dict(unchanged=True,files_checked=len(files),files=files),indent=2))
print('trace/off/off diagnostics',len(rows),'C64 files',len(files))
