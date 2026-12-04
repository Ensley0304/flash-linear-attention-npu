"""Matched legacy16 / P8C8-in20 / P12C8-in20 and C64 full calls."""
import argparse,csv,hashlib,json,re,shlex,statistics,subprocess,sys,time
from pathlib import Path

p=argparse.ArgumentParser()
for k in ('old','bulk','slots','bridges','pool','output','accuracy','reference','case_file'):
    p.add_argument('--'+k.replace('_','-'),type=Path,required=True)
p.add_argument('--reverse',action='store_true')
p.add_argument('--card',type=int,default=7);p.add_argument('--chip',type=int,default=1)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);a.accuracy.mkdir(parents=True,exist_ok=True)
rows=[]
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
def stats(tasks):
    samples=[float(x['Task Duration(us)']) for x in tasks]
    return dict(samples_us=samples,median_us=statistics.median(samples),min_us=min(samples),max_us=max(samples))
for tokens in (16384,131072):
    label=f'h8-t{tokens}-dense';assert not occupancy(label+'-before')
    cmd=[sys.executable,'tests/check_chunk_kda_c32_replay.py','--directory',str(a.old),
         '--full-bulk-directory',str(a.bulk),'--slot-directory',str(a.slots),
         '--bridge-directory',str(a.bridges),'--bridge-configs','dl','dgl',
         '--pool-directory',str(a.pool),'--sync-base','--heads','8','--tokens',str(tokens)]
    if a.reverse:cmd+=['--pool-reverse']
    accuracy=a.accuracy/(label+'.json')
    if not accuracy.exists():
        with accuracy.with_suffix('.log').open('w') as log:
            subprocess.run(cmd+['--repeat','1','--fp64-reference-dir',str(a.reference),
                '--mixed-case-file',str(a.case_file),'--c64','--result',str(accuracy)],stdout=log,stderr=subprocess.STDOUT,check=True)
    acc=json.loads(accuracy.read_text());assert acc['pool_output_state_bytewise']
    assert acc['pool_precision']['pool12']['mixed_output']['result']
    assert acc['pool_precision']['pool12']['state']['nonfinite']==0
    for mode in ('pool8','pool12'):
        assert acc['loaded_objects'][mode]['sha256']==hashlib.sha256((a.pool/(mode+'.o')).read_bytes()).hexdigest()
    profile=a.output/label;audit=[];invalid=[]
    with (a.output/(label+'.log')).open('w') as log:
        proc=subprocess.Popen(['msprof','--application='+shlex.join(cmd+['--repeat','5','--c64','--result',str(a.output/(label+'.json'))]),
            '--output='+str(profile),'--aic-metrics=PipeUtilization'],stdout=log,stderr=subprocess.STDOUT)
        start=time.monotonic();check=0
        while proc.poll() is None:
            for pid in occupancy(label+f'-during-{check}'):
                own=proc.pid in ancestors(pid)
                try:command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
                except FileNotFoundError:command='exited before attribution'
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
    def select(name):return [x for x in raw if x['Op Name']==name]
    variants={k:select(v) for k,v in dict(legacy='chunk_kda_c32_replay_full_bridge_dgl',p8='chunk_kda_c32_pool8',p12='chunk_kda_c32_pool12').items()}
    assert {k:len(v) for k,v in variants.items()}==dict(legacy=15 if not a.reverse else 8,p8=15,p12=8 if not a.reverse else 15)
    expected_mappings={k:sorted({(x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in v}) for k,v in variants.items()}
    assert len(expected_mappings['p8'])==len(expected_mappings['p12'])==len(expected_mappings['legacy'])==1
    assert expected_mappings['p8']==expected_mappings['p12']
    assert expected_mappings['p12'][0][1:] == ('20','40'),expected_mappings
    row=dict(case=label,valid=not invalid,external_or_unknown_pids=invalid,mapping=expected_mappings,
             variants={k:stats(v[3:8]) for k,v in variants.items()},loaded_objects=json.loads((a.output/(label+'.json')).read_text())['loaded_objects'])
    original=select('chunk_kda_c32_replay_full');assert len(original)==15
    row['original']=stats(original[3:8]);row['original_again']=stats(original[10:15])
    for k,v in variants.items():
        if len(v)==15:row['variants'][k+'_again']=stats(v[10:15])
    c64=[]
    for name in ('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize'):
        tasks=[x for x in raw if x['Op Name'].endswith('_'+name+'_'+name)];assert len(tasks)==7
        row[name]=stats(tasks[2:7]);c64.append(row[name]['samples_us'])
    sums=[sum(x) for x in zip(*c64)];row['c64_full']=dict(samples_us=sums,median_us=statistics.median(sums),min_us=min(sums),max_us=max(sums))
    row['pool12_over_legacy']=row['variants']['p12']['median_us']/row['variants']['legacy']['median_us']
    row['pool12_over_p8']=row['variants']['p12']['median_us']/row['variants']['p8']['median_us']
    row['c64_over_pool12']=row['c64_full']['median_us']/row['variants']['p12']['median_us']
    rows.append(row);(a.output/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
    assert not invalid,('interference',invalid)
