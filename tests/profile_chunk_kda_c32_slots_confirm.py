"""Reverse-order confirmation of four observed positive full-forward cases."""
import argparse,csv,json,os,re,shlex,statistics,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser()
for key in ('old','bulk','slots','output'):p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--cases',nargs='*',help='optional exact case labels for replacing only disturbed rows')
p.add_argument('--card',type=int,required=True);p.add_argument('--chip',type=int,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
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
for h,t,varlen in ((4,16384,False),(4,131072,False),(4,16384,True),(8,131072,True)):
    label=f'h{h}-t{t}-'+('varlen' if varlen else 'dense')
    if a.cases and label not in a.cases:continue
    assert not occupancy(label+'-before'),('occupied',label)
    args=[sys.executable,'tests/check_chunk_kda_c32_replay.py','--directory',str(a.old),
          '--full-bulk-directory',str(a.bulk),'--slot-directory',str(a.slots),'--sync-base',
          '--confirm-slots','--heads',str(h),'--tokens',str(t),'--repeat','5',
          '--result',str(a.output/(label+'.json'))]
    args+=['--varlen'] if varlen else ['--quartet']
    audit=[];invalid=[];profile=a.output/label
    with (a.output/(label+'.log')).open('w') as log:
        proc=subprocess.Popen(['msprof','--application='+shlex.join(args),'--output='+str(profile),
            '--aic-metrics=PipeUtilization'],stdout=log,stderr=subprocess.STDOUT)
        start=time.monotonic();check=0
        while proc.poll() is None:
            for pid in occupancy(label+f'-during-{check}'):
                own=proc.pid in ancestors(pid)
                try:cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
                except FileNotFoundError:cmd='exited before ownership check'
                audit.append(dict(time_s=time.monotonic()-start,pid=pid,own=own,command=cmd))
                if not own:invalid.append(pid)
            check+=1
            if time.monotonic()-start>900:
                proc.terminate();proc.wait();raise TimeoutError(label)
            time.sleep(2)
        assert proc.returncode==0,(label,proc.returncode)
    for pid in occupancy(label+'-after'):
        if not any(x['pid']==pid and x['own'] for x in audit):invalid.append(pid)
    (a.output/(label+'-processes.json')).write_text(json.dumps(audit,indent=2))
    tasks=[]
    for path in profile.rglob('op_summary_*.csv'):tasks+=list(csv.DictReader(path.open()))
    expected=[f'chunk_kda_c32_replay_{m}' for m in ('full_slots','full','full_slots') for _ in range(7)]
    assert [x['Op Name'] for x in tasks[-21:]]==expected
    b=[x for x in tasks if x['Op Name']=='chunk_kda_c32_replay_full_slots']
    old=[x for x in tasks if x['Op Name']=='chunk_kda_c32_replay_full']
    assert len(b)==15 and len(old)==8,(len(b),len(old))
    mapping={(x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in old+b};assert len(mapping)==1
    def stats(v):
        s=[float(x['Task Duration(us)']) for x in v]
        return dict(samples_us=s,median_us=statistics.median(s),min_us=min(s),max_us=max(s))
    row=dict(case=label,slots=stats(b[3:8]),old=stats(old[3:8]),slots_again=stats(b[10:15]),
             mapping=list(mapping)[0],valid=not invalid,unknown_or_external_pids=invalid)
    row['slots_over_old']=row['slots']['median_us']/row['old']['median_us']
    row['slots_again_over_old']=row['slots_again']['median_us']/row['old']['median_us']
    rows.append(row);(a.output/'summary.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(row),flush=True)
    assert not invalid,('external/unknown',invalid)
