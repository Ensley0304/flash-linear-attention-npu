"""Frozen six routes + fixed16-MIX H8 V128 lag; no P12 gain attribution."""
import argparse,csv,hashlib,json,re,shlex,statistics,subprocess,sys,time
from pathlib import Path
CASES=((4,16384,False,'gl'),(4,16384,True,'g'),(4,131072,False,'dgl'),(4,131072,True,'old'),
       (8,16384,False,'fixed8_lag'),(8,16384,True,'l'),(8,131072,False,'fixed8_lag'),(8,131072,True,'old'))
p=argparse.ArgumentParser()
for k in ('old','bulk','slots','bridges','fixed8','output','accuracy','fallback_accuracy','reference','case_file'):
    p.add_argument('--'+k.replace('_','-'),type=Path,required=True)
p.add_argument('--worker',action='store_true');p.add_argument('--card',type=int,default=5);p.add_argument('--chip',type=int,default=1)
p.add_argument('--fresh-accuracy-root',type=Path,help='reuse this turn exact-object H8 FP64 receipts; avoid CPU oracle in timing session')
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);a.accuracy.mkdir(parents=True,exist_ok=True)
def selection(h,t,var,config):
    label=f'h{h}-t{t}-'+('varlen' if var else 'dense')
    selected='full' if config=='old' else 'fixed8_lag' if config=='fixed8_lag' else f'bridge_{config}_full'
    entry='chunk_kda_c32_fixed8_lag' if config=='fixed8_lag' else 'chunk_kda_c32_replay_full' if config=='old' else f'chunk_kda_c32_replay_full_bridge_{config}'
    return label,selected,entry
def command(h,t,var,config):
    label,selected,entry=selection(h,t,var,config)
    partners={'gl':['l','gl'],'dgl':['dl','dgl'],'fixed8_lag':['dl','dgl']}.get(config,[config] if config!='old' else ['l'])
    args=[sys.executable,'tests/check_chunk_kda_c32_replay.py','--directory',str(a.old),
        '--full-bulk-directory',str(a.bulk),'--slot-directory',str(a.slots),
        '--bridge-directory',str(a.bridges),'--bridge-configs',*partners,
        '--sync-base','--heads',str(h),'--tokens',str(t),'--c64']
    if config=='fixed8_lag':args+=['--fixed8-directory',str(a.fixed8),'--fixed8-compare','--pool-poison-check']
    else:args+=['--selected-full',selected]
    if var:args+=['--varlen']
    elif h==4:args+=['--quartet']
    return args
if a.worker:
    import check_chunk_kda_c32_replay as harness
    for h,t,var,config in CASES:
        label,selected,entry=selection(h,t,var,config)
        sys.argv=command(h,t,var,config)[1:]+['--repeat','5','--result',str(a.output/(label+'.json'))]
        if config=='fixed8_lag' and not a.fresh_accuracy_root:sys.argv+=['--fp64-reference-dir',str(a.reference),'--mixed-case-file',str(a.case_file)]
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
    if config=='fixed8_lag' and not a.fresh_accuracy_root:
        # Same-dtype scheduling is already bytewise checked before timing in
        # this one-context worker. Fresh FP64/mixed receipt is saved by it;
        # avoid another fragile TSD open solely for repeated host comparison.
        precisions[label]=(None,None,hashlib.sha256((a.fixed8/'fixed8_lag.o').read_bytes()).hexdigest())
        continue
    path=(a.fresh_accuracy_root if config=='fixed8_lag' else a.fallback_accuracy)/(label+'.json')
    receipt=json.loads(path.read_text());source=a.old/'full.o' if config=='old' else a.fixed8/'fixed8_lag.o' if config=='fixed8_lag' else a.bridges/config/'full.o'
    assert receipt['loaded_objects'][selected]['sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
    precision=receipt['bridge_precision']['dgl'] if config=='fixed8_lag' else dict(output=receipt['fp64_output'],state=receipt['fp64_state'],mixed_output=receipt['mixed_original_output']) if config=='old' else receipt['bridge_precision'][config]
    if config=='fixed8_lag':assert receipt['fixed8_output_state_prepared_bytewise']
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
            audit.append(dict(pid=pid,own=own,command=command,time_s=time.monotonic()-start,observed_monotonic=time.monotonic()))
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
    tail=tasks[-21:]
    if config!='fixed8_lag':assert [x['Op Name'] for x in tasks[-28:-21]]==[entry]*7
    c64=[];names=[]
    for name in ('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize'):
        group=[x for x in tail if x['Op Name'].endswith('_'+name+'_'+name)];assert len(group)==7
        c64.append([float(x['Task Duration(us)']) for x in group[2:7]]);names.append(group[0]['Op Name'])
    assert [x['Op Name'] for x in tail]==names*7
    mapping={(x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in target};assert len(mapping)==1
    sample=stats([float(x['Task Duration(us)']) for x in target[3:8]]);baseline=stats([sum(v) for v in zip(*c64)])
    receipt,precision,digest=precisions[label];run=json.loads((a.output/(label+'.json')).read_text())
    assert run['loaded_objects'][selected]['sha256']==digest
    if config=='fixed8_lag' and not a.fresh_accuracy_root:
        assert run['fixed8_output_state_prepared_bytewise']
        receipt=a.output/(label+'.json');precision=run['bridge_precision']['dgl']
        assert precision['mixed_output']['result'] and precision['output']['nonfinite']==precision['state']['nonfinite']==0
    windows=run['timing_windows'];begin=min(x['begin_monotonic'] for x in windows);end=max(x['end_monotonic'] for x in windows)
    # Poll period2s. Conservatively include one period on either side, and
    # never reclassify an observed foreign PID as our cleanup process.
    interference=[x for x in audit if not x['own'] and begin-2<=x['observed_monotonic']<=end+2]
    if invalid and not any(not x['own'] for x in audit):interference=[dict(reason='unattributed post-run PID',pids=invalid)]
    row=dict(case=label,strategy=config,valid=not interference,mapping=list(mapping)[0],selected=sample,c64_full=baseline,
        c64_h=stats(c64[1]),c64_over_selected=baseline['median_us']/sample['median_us'],selected_over_c64=sample['median_us']/baseline['median_us'],
        object_sha256=digest,precision=precision,precision_receipt=str(receipt),precision_reused_exact_object=config!='fixed8_lag' or bool(a.fresh_accuracy_root),
        timing_window_monotonic=[begin,end],external_or_unknown_observations=interference,
        input_seed=20261201,single_mix_per_call=True,c64_tasks_per_call=3)
    if config=='fixed8_lag':
        before=[x for x in tasks if x['Op Name']=='chunk_kda_c32_replay_full_bridge_dgl'];assert len(before)==15
        row['fixed_resource_baseline']=stats([float(x['Task Duration(us)']) for x in before[3:8]])
        row['fixed_resource_baseline_again']=stats([float(x['Task Duration(us)']) for x in before[10:15]])
        row['lag_over_fixed_baseline']=sample['median_us']/row['fixed_resource_baseline']['median_us']
    else:
        row['fixed_resource_baseline']=sample
        row['lag_over_fixed_baseline']=1.0
    rows.append(row)
(a.output/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows),flush=True)
assert all(x['valid'] for x in rows),('interfered rows',[x['case'] for x in rows if not x['valid']])
