"""Separate trace perturbation, simulator completeness and C64 identity."""
import argparse,csv,hashlib,json,statistics
from pathlib import Path
from c32_profile_guard import interference
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root;read=lambda f:json.loads(f.read_text())
rows=[]
replacements=read(root/'trace-replacements.json');invalid=[]
for policy in (0,1,2):
 batch=root/f'p{policy}-long-trace-v4';stream=[]
 for f in (batch/'all-cases').rglob('op_summary_*.csv'):stream+=list(csv.DictReader(f.open()))
 for f in sorted(batch.glob('h*.json')):
  r=read(f);bad=interference(read(batch/'processes.json'),r['timing_windows'])
  if bad:
   original=str(f.relative_to(root));assert original in replacements
   replacement=root/replacements[original];new=read(replacement)
   for key in ('tokens','heads','cu','g5_key','physical_device_selector'):assert r[key]==new[key]
   for key in ('g4_full','notrace_full'):assert r['loaded_objects'][key]['sha256']==new['loaded_objects'][key]['sha256']
   invalid.append(dict(path=original,foreign=bad,replaced_by=replacements[original]))
   f=replacement;r=new
   assert not interference(read(f.parent/'processes.json'),r['timing_windows'])
   current=[]
   for raw in (f.parent/'all-cases').rglob('op_summary_*.csv'):current+=list(csv.DictReader(raw.open()))
  else:current=stream
  name='chunk_kda_c32_g5_'+r['g5_key']+'_full';v=[float(x['Task Duration(us)']) for x in current if x['Op Name']==name]
  assert len(v)==23,(f,len(v))
  stat=lambda x:dict(samples_us=x,median_us=statistics.median(x),min_us=min(x),max_us=max(x))
  rows.append(dict(case=f.stem,policy=policy,off=stat(v[4:9]),trace=stat(v[11:16]),off_again=stat(v[18:23]),trace_over_off=statistics.median(v[11:16])/statistics.median(v[4:9])))
assert len(rows)==12
(root/'trace-perturbation-final.json').write_text(json.dumps(rows,indent=2))
(root/'trace-invalid-originals.json').write_text(json.dumps(invalid,indent=2))
manifest=read(Path('/data/codex-kda-c32-supply-20261204/c64-manifest-reference.json'));files={}
def walk(x):
 if isinstance(x,dict):
  for k,v in x.items():
   if k.startswith('/') and isinstance(v,str) and len(v)==64:files[k]=v
   walk(v)
 elif isinstance(x,list):
  for v in x:walk(v)
walk(manifest);assert len(files)==120
for path,digest in files.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
(root/'c64-manifest-check-final.json').write_text(json.dumps(dict(unchanged=True,files_checked=120,files=files),indent=2))
sim=[]
for version in (1,2):
 log=(root/f'sim-consumer4-v{version}.log').read_text();parsed=list((root/f'sim-consumer4-v{version}').rglob('visualize_data.bin'))
 # A parsed three-lane duration table does NOT override application failure.
 complete='one physical MIX consumer finished' in log and 'Profiling data parse finished' in log and 'Running task failed' not in log and 'killed by signal' not in log
 sim.append(dict(version=version,complete=complete,parsed_bins=[str(x) for x in parsed],scope='failed initialization snapshot, not four-chunk steady state' if parsed and not complete else 'no usable trace'))
assert not any(x['complete'] for x in sim)
(root/'simulator-status-final.json').write_text(json.dumps(sim,indent=2))
print('G5 diagnostic/off pairs12; C64 files120; simulator incomplete explicitly retained')
