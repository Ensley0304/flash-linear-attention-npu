"""Fixed bridge factorial: accuracy before same-chip Task Duration A/B/A."""
import argparse,csv,hashlib,json,os,re,shlex,statistics,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser()
for name in ('old','bulk','base','bridges','output','accuracy','reference','case_file'):
 p.add_argument('--'+name.replace('_','-'),type=Path,required=True)
p.add_argument('--full',action='store_true')
p.add_argument('--configs',nargs='+',default=['d','g','dg'])
p.add_argument('--card',type=int,default=7);p.add_argument('--chip',type=int,default=1)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);a.accuracy.mkdir(parents=True,exist_ok=True)
rows=[]
def occupancy(label):
 v=subprocess.run(['npu-smi','info','-t','proc-mem','-i',str(a.card),'-c',str(a.chip)],text=True,capture_output=True,check=True)
 text=v.stdout+v.stderr;(a.output/(label+'.occupancy.txt')).write_text(text)
 return [int(x) for x in re.findall(r'Process id:\s*(\d+)',text)]
def ancestors(pid):
 seen=set()
 while pid>1 and pid not in seen:
  seen.add(pid)
  try:pid=int(Path(f'/proc/{pid}/stat').read_text().split(') ')[1].split()[1])
  except (FileNotFoundError,ValueError):break
 return seen
cases=[(4,131072,False),(8,131072,False),(8,131072,True)]
if a.full:cases=[(h,t,v) for h in (4,8) for t in (16384,131072) for v in (False,True)]
for h,t,varlen in cases:
 label=f'h{h}-t{t}-'+('varlen' if varlen else 'dense');assert not occupancy(label+'-before')
 args=[sys.executable,'tests/check_chunk_kda_c32_replay.py','--directory',str(a.old),
       '--full-bulk-directory',str(a.bulk),'--slot-directory',str(a.base),'--bridge-directory',str(a.bridges),
       '--sync-base','--heads',str(h),'--tokens',str(t),'--bridge-configs',*a.configs]
 if h==4 and not varlen:args+=['--quartet']
 if varlen:args+=['--varlen']
 accpath=a.accuracy/(label+'.json')
 if not accpath.exists():
  with accpath.with_suffix('.log').open('w') as log:
   subprocess.run(args+['--repeat','1','--fp64-reference-dir',str(a.reference),'--mixed-case-file',str(a.case_file),
                        '--result',str(accpath)]+(['--c64'] if a.full else []),stdout=log,stderr=subprocess.STDOUT,check=True)
 acc=json.loads(accpath.read_text())
 assert acc['mixed_original_output']['result'],('original model accuracy failed',label)
 for config in a.configs:
  report=acc['bridge_precision'][config]
  assert report['mixed_output']['result'] and report['output']['nonfinite']==0 and report['state']['nonfinite']==0,(label,config,report)
  for mode in ('full','ho','h'):
   key=f'bridge_{config}_{mode}';assert acc['loaded_objects'][key]['sha256']==hashlib.sha256((a.bridges/config/(mode+'.o')).read_bytes()).hexdigest()
 result=a.output/(label+'.json');cmd=args+['--repeat','5','--result',str(result)]
 if not a.full:cmd+=['--bridge-core']
 else:cmd+=['--c64']
 audit=[];invalid=[];profile=a.output/label
 with (a.output/(label+'.log')).open('w') as log:
  proc=subprocess.Popen(['msprof','--application='+shlex.join(cmd),'--output='+str(profile),
       '--aic-metrics=PipeUtilization'],stdout=log,stderr=subprocess.STDOUT)
  start=time.monotonic();check=0
  while proc.poll() is None:
   for pid in occupancy(label+f'-during-{check}'):
    own=proc.pid in ancestors(pid)
    try:command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    except FileNotFoundError:command='exited before ownership check'
    audit.append(dict(time_s=time.monotonic()-start,pid=pid,own=own,command=command))
    if not own:invalid.append(pid)
   check+=1
   if time.monotonic()-start>900:proc.terminate();proc.wait();raise TimeoutError(label)
   time.sleep(2)
  assert proc.returncode==0,(label,proc.returncode)
 for pid in occupancy(label+'-after'):
  if not any(x['pid']==pid and x['own'] for x in audit):invalid.append(pid)
 (a.output/(label+'-processes.json')).write_text(json.dumps(audit,indent=2))
 raw=[]
 for path in profile.rglob('op_summary_*.csv'):raw+=list(csv.DictReader(path.open()))
 target='full' if a.full else 'h'
 def select(name):return [x for x in raw if x['Op Name']==name]
 def stats(rs):
  v=[float(x['Task Duration(us)']) for x in rs]
  return dict(samples_us=v,median_us=statistics.median(v),min_us=min(v),max_us=max(v))
 base=select('chunk_kda_c32_replay_'+target+'_slots');assert len(base)==15
 variants={c:select(f'chunk_kda_c32_replay_{target}_bridge_{c}') for c in a.configs}
 assert all(len(x)==8 for x in variants.values())
 mapping={(x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in base+sum(variants.values(),[])};assert len(mapping)==1
 row=dict(case=label,base=stats(base[3:8]),base_again=stats(base[10:15]),
          variants={c:stats(x[3:8]) for c,x in variants.items()},mapping=list(mapping)[0],valid=not invalid,
          unknown_or_external_pids=invalid,accuracy=str(accpath))
 row['variant_over_base']={c:x['median_us']/row['base']['median_us'] for c,x in row['variants'].items()}
 if a.full:
  old=select('chunk_kda_c32_replay_full');assert len(old)==8
  row['old']=stats(old[3:8]);c64=[]
  for name in ('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize'):
   x=[x for x in raw if x['Op Name'].endswith('_'+name+'_'+name)];assert len(x)==7
   row[name]=stats(x[2:7]);c64.append(row[name]['samples_us'])
  v=[sum(x) for x in zip(*c64)]
  row['c64_full']=dict(samples_us=v,median_us=statistics.median(v),min_us=min(v),max_us=max(v))
  row['c64_over_variant']={c:row['c64_full']['median_us']/x['median_us'] for c,x in row['variants'].items()}
 rows.append(row);(a.output/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
 assert not invalid,('external device task',invalid)
