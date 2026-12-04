"""Eight complete paired calls in one NPU context, avoiding repeated TSD opens."""
import argparse,csv,hashlib,json,re,shlex,statistics,subprocess,sys,time
from pathlib import Path
CASES=((4,16384,False,'gl'),(4,16384,True,'g'),(4,131072,False,'dgl'),(4,131072,True,'old'),
       (8,16384,False,'pool12'),(8,16384,True,'l'),(8,131072,False,'pool12'),(8,131072,True,'old'))
p=argparse.ArgumentParser()
for k in ('old','bulk','slots','bridges','pool','output','pool_accuracy','fallback_accuracy'):
    p.add_argument('--'+k.replace('_','-'),type=Path,required=True)
p.add_argument('--worker',action='store_true');p.add_argument('--card',type=int,default=5);p.add_argument('--chip',type=int,default=1)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
def selection(h,t,var,config):
    label=f'h{h}-t{t}-'+('varlen' if var else 'dense')
    selected='full' if config=='old' else 'pool12' if config=='pool12' else f'bridge_{config}_full'
    entry='chunk_kda_c32_pool12' if config=='pool12' else 'chunk_kda_c32_replay_full' if config=='old' else f'chunk_kda_c32_replay_full_bridge_{config}'
    return label,selected,entry
if a.worker:
    import check_chunk_kda_c32_replay as harness
    for h,t,var,config in CASES:
        label,selected,entry=selection(h,t,var,config)
        partners={'gl':['l','gl'],'dgl':['dl','dgl'],'pool12':['dl','dgl']}.get(config,[config] if config!='old' else ['l'])
        sys.argv=['private-selected','--directory',str(a.old),'--full-bulk-directory',str(a.bulk),
            '--slot-directory',str(a.slots),'--bridge-directory',str(a.bridges),'--bridge-configs',*partners,
            '--selected-full',selected,'--sync-base','--heads',str(h),'--tokens',str(t),'--repeat','5',
            '--c64','--result',str(a.output/(label+'.json'))]
        if config=='pool12':sys.argv+=['--pool-directory',str(a.pool)]
        if var:sys.argv+=['--varlen']
        elif h==4:sys.argv+=['--quartet']
        print('CASE_BEGIN',label,flush=True);harness.main();print('CASE_END',label,flush=True)
    raise SystemExit(0)

def occupancy(label):
    r=subprocess.run(['npu-smi','info','-t','proc-mem','-i',str(a.card),'-c',str(a.chip)],capture_output=True,text=True,check=True)
    text=r.stdout+r.stderr;(a.output/(label+'.occupancy.txt')).write_text(text)
    return [int(x) for x in re.findall(r'Process id:\s*(\d+)',text)]
def ancestors(pid):
    seen=set()
    while pid>1 and pid not in seen:
        seen.add(pid)
        try:pid=int(Path(f'/proc/{pid}/stat').read_text().split(') ')[1].split()[1])
        except (FileNotFoundError,ValueError):break
    return seen
def stats(v):return dict(samples_us=v,median_us=statistics.median(v),min_us=min(v),max_us=max(v))
precisions={}
for h,t,var,config in CASES:
    label,selected,entry=selection(h,t,var,config)
    path=(a.pool_accuracy if config=='pool12' else a.fallback_accuracy)/(label+'.json')
    receipt=json.loads(path.read_text());source=a.old/'full.o' if config=='old' else a.pool/'pool12.o' if config=='pool12' else a.bridges/config/'full.o'
    assert receipt['loaded_objects'][selected]['sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
    precision=receipt['pool_precision']['pool12'] if config=='pool12' else dict(output=receipt['fp64_output'],state=receipt['fp64_state'],mixed_output=receipt['mixed_original_output']) if config=='old' else receipt['bridge_precision'][config]
    assert precision['mixed_output']['result'] and precision['output']['nonfinite']==precision['state']['nonfinite']==0
    precisions[label]=(path,precision,receipt['loaded_objects'][selected]['sha256'])
assert not occupancy('before')
audit=[];invalid=[]
cmd=[sys.executable,str(Path(__file__)),*sys.argv[1:],'--worker']
with (a.output/'profile.log').open('w') as log:
    proc=subprocess.Popen(['msprof','--application='+shlex.join(cmd),'--output='+str(a.output/'all-cases'),'--aic-metrics=PipeUtilization'],stdout=log,stderr=subprocess.STDOUT)
    start=time.monotonic();check=0
    while proc.poll() is None:
        for pid in occupancy(f'during-{check}'):
            own=proc.pid in ancestors(pid)
            try:command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
            except FileNotFoundError:command='exited before attribution'
            audit.append(dict(pid=pid,own=own,command=command,time_s=time.monotonic()-start))
            if not own:invalid.append(pid)
        check+=1
        if time.monotonic()-start>900:proc.terminate();proc.wait();raise TimeoutError('batch')
        time.sleep(2)
    assert proc.returncode==0,proc.returncode
for pid in occupancy('after'):
    if not any(x['pid']==pid and x['own'] for x in audit):invalid.append(pid)
(a.output/'processes.json').write_text(json.dumps(audit,indent=2))
raw=[]
for path in (a.output/'all-cases').rglob('op_summary_*.csv'):raw+=list(csv.DictReader(path.open()))
captures=[i for i,x in enumerate(raw) if x['Op Name']=='chunk_kda_c32_replay_capture'];assert len(captures)==8
rows=[]
for (h,t,var,config),capture in zip(CASES,captures):
    label,selected,entry=selection(h,t,var,config)
    finalize=[i for i in range(capture,len(raw)) if raw[i]['Op Name'].endswith('_ChunkKdaFwdFinalize_ChunkKdaFwdFinalize')][:7]
    assert len(finalize)==7
    tasks=raw[capture-1:finalize[-1]+1];assert tasks[0]['Op Name']=='chunk_kda_c32_replay_full'
    target=[x for x in tasks if x['Op Name']==entry];assert len(target)==8,(label,len(target))
    tail=tasks[-28:];assert [x['Op Name'] for x in tail[:7]]==[entry]*7
    c64=[];names=[]
    for name in ('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize'):
        group=[x for x in tail[7:] if x['Op Name'].endswith('_'+name+'_'+name)];assert len(group)==7
        c64.append([float(x['Task Duration(us)']) for x in group[2:7]]);names.append(group[0]['Op Name'])
    assert [x['Op Name'] for x in tail[7:]]==names*7
    mapping={(x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in target};assert len(mapping)==1
    sample=stats([float(x['Task Duration(us)']) for x in target[3:8]]);baseline=stats([sum(v) for v in zip(*c64)])
    receipt,precision,digest=precisions[label];run=json.loads((a.output/(label+'.json')).read_text())
    assert run['loaded_objects'][selected]['sha256']==digest
    row=dict(case=label,strategy=config,valid=not invalid,mapping=list(mapping)[0],selected=sample,c64_full=baseline,
        c64_h=stats(c64[1]),c64_over_selected=baseline['median_us']/sample['median_us'],selected_over_c64=sample['median_us']/baseline['median_us'],
        object_sha256=digest,precision=precision,precision_receipt=str(receipt),precision_reused_exact_object=config!='pool12',
        input_seed=20261201,single_mix_per_call=True,c64_tasks_per_call=3)
    rows.append(row)
(a.output/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows),flush=True)
assert not invalid,('external_or_unknown_pids',invalid)
