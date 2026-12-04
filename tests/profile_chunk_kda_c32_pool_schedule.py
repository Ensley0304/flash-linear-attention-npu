"""P12 mapped FULL/HO/H diagnostics; optional sparse trace, separate timing."""
import argparse,csv,json,os,re,shlex,statistics,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser()
for k in ('old','bulk','slots','bridges','pool','schedule','output'):p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--worker',action='store_true');p.add_argument('--short',action='store_true');p.add_argument('--trace',action='store_true')
p.add_argument('--allow-a2-pool',action='store_true')
p.add_argument('--card',type=int,default=5);p.add_argument('--chip',type=int,default=1)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
cases=[(t,False) for t in (16384,131072)]
if a.short:cases=[(32*n,i) for n in (2,3,5,9) for i in (False,True)]
if a.worker:
    import check_chunk_kda_c32_replay as harness
    for t,initial in cases:
        label=f't{t}-'+('initial' if initial else 'zero')
        sys.argv=['mapped-diagnostic','--directory',str(a.old),'--full-bulk-directory',str(a.bulk),
            '--slot-directory',str(a.slots),'--bridge-directory',str(a.bridges),'--bridge-configs','dl','dgl',
            '--pool-directory',str(a.pool),'--pool-schedule-directory',str(a.schedule),'--pool-poison-check',
            '--sync-base','--heads','8','--tokens',str(t),'--repeat','1' if a.short else '5',
            '--pool-diagnostic','--result',str(a.output/(label+'.json'))]
        if initial:sys.argv+=['--initial']
        if a.trace:sys.argv+=['--pool-causal-trace']
        if a.allow_a2_pool:sys.argv+=['--allow-a2-pool']
        print('BEGIN',label,flush=True);harness.main();print('END',label,flush=True)
    raise SystemExit(0)
def occupancy(label):
    r=subprocess.run(['npu-smi','info','-t','proc-mem','-i',str(a.card),'-c',str(a.chip)],text=True,capture_output=True,check=True)
    text=r.stdout+r.stderr;(a.output/(label+'.occupancy.txt')).write_text(text)
    return [int(x) for x in re.findall(r'Process id:\s*(\d+)',text)]
def ancestors(pid):
    seen=set()
    while pid>1 and pid not in seen:
        seen.add(pid)
        try:pid=int(Path(f'/proc/{pid}/stat').read_text().split(') ')[1].split()[1])
        except (FileNotFoundError,ValueError):break
    return seen
assert not a.short and not occupancy('before')
audit=[];invalid=[]
with (a.output/'profile.log').open('w') as log:
    cmd=[sys.executable,__file__,*sys.argv[1:],'--worker']
    proc=subprocess.Popen(['msprof','--application='+shlex.join(cmd),'--output='+str(a.output/'all-cases'),'--aic-metrics=PipeUtilization'],stdout=log,stderr=subprocess.STDOUT)
    start=time.monotonic();counter=0
    while proc.poll() is None:
        for pid in occupancy(f'during-{counter}'):
            own=proc.pid in ancestors(pid)
            try:command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
            except FileNotFoundError:command='exited before attribution'
            audit.append(dict(pid=pid,own=own,command=command,time_s=time.monotonic()-start))
            if not own:invalid.append(pid)
        counter+=1
        if time.monotonic()-start>900:proc.terminate();proc.wait();raise TimeoutError('diagnostic')
        time.sleep(2)
    assert proc.returncode==0,proc.returncode
for pid in occupancy('after'):
    if not any(x['pid']==pid and x['own'] for x in audit):invalid.append(pid)
(a.output/'processes.json').write_text(json.dumps(audit,indent=2))
raw=[]
for path in (a.output/'all-cases').rglob('op_summary_*.csv'):raw+=list(csv.DictReader(path.open()))
captures=[i for i,x in enumerate(raw) if x['Op Name']=='chunk_kda_c32_replay_capture'];assert len(captures)==2
rows=[]
def stats(tasks):
    v=[float(x['Task Duration(us)']) for x in tasks]
    return dict(samples_us=v,median_us=statistics.median(v),min_us=min(v),max_us=max(v))
for j,(tokens,initial) in enumerate(cases):
    label=f't{tokens}-zero';tasks=raw[captures[j]:captures[j+1] if j+1<len(captures) else len(raw)]
    modes={k:[x for x in tasks if x['Op Name']=='chunk_kda_c32_'+k] for k in ('pool12','pool12_full','pool12_ho','pool12_h')}
    assert {k:len(v) for k,v in modes.items()}==dict(pool12=15,pool12_full=8,pool12_ho=8,pool12_h=8)
    mapping={(x['Device_id'],x['Block Num'],x['Mix Block Num']) for v in modes.values() for x in v};assert mapping=={(os.environ['ASCEND_RT_VISIBLE_DEVICES'],'20','40')}
    result=json.loads((a.output/(label+'.json')).read_text());assert result['pool_schedule_bytewise']
    row=dict(case=label,trace=a.trace,valid=not invalid,mapping=list(mapping)[0],loaded_objects=result['loaded_objects'],
        modes={k:stats(v[3:8]) for k,v in modes.items()},pool12_again=stats(modes['pool12'][10:15]))
    rows.append(row)
(a.output/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows),flush=True)
assert not invalid,invalid
