"""Three same-chip H-only A/B/A sessions, with immutable old objects."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import time

p=argparse.ArgumentParser()
p.add_argument('--old',type=Path,required=True)
p.add_argument('--bulk',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--card',type=int,required=True);p.add_argument('--chip',type=int,required=True)
p.add_argument('--sync-base',action='store_true')
p.add_argument('--full',action='store_true')
p.add_argument('--reference-dir',type=Path)
p.add_argument('--slots',type=Path)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
rows=[]
def occupancy(label):
    r=subprocess.run(['npu-smi','info','-t','proc-mem','-i',str(a.card),'-c',str(a.chip)],
                     text=True,capture_output=True,check=True)
    text=r.stdout+r.stderr
    (a.output/(label+'.occupancy.txt')).write_text(text)
    return [int(x) for x in re.findall(r'Process id:\s*(\d+)',text)]
def ancestors(pid):
    result=set()
    while pid>1 and pid not in result:
        result.add(pid)
        try: pid=int(Path(f'/proc/{pid}/stat').read_text().split(') ')[1].split()[1])
        except (FileNotFoundError,ValueError): break
    return result
cases=[(8,131072,False,False),(4,131072,True,False),(8,131072,False,True)]
if a.full:cases=[(h,t,h==4 and not varlen,varlen) for h in (4,8)
                for t in (16384,131072) for varlen in (False,True)]
for h,t,quartet,varlen in cases:
    label=f'h{h}-t{t}-'+('varlen' if varlen else 'dense')
    if occupancy(label+'-before'):raise RuntimeError('Occupied before '+label)
    cmd=[sys.executable,'tests/check_chunk_kda_c32_replay.py','--directory',str(a.old),
        '--full-bulk-directory' if a.full else '--core-bulk-directory',str(a.bulk),
        '--heads',str(h),'--tokens',str(t),
        '--repeat','5','--result',str(a.output/(label+'.json'))]
    if quartet:cmd+=['--quartet']
    if varlen:cmd+=['--varlen']
    if a.sync_base:cmd+=['--sync-base']
    if a.full:cmd+=['--c64']
    if a.reference_dir:cmd+=['--fp64-reference-dir',str(a.reference_dir)]
    if a.slots:cmd+=['--slot-directory',str(a.slots)]
    profile=a.output/label
    evidence=[];invalid=[]
    with (a.output/(label+'.log')).open('w') as log:
        proc=subprocess.Popen(['msprof','--application='+shlex.join(cmd),
            '--output='+str(profile),'--aic-metrics=PipeUtilization'],stdout=log,stderr=subprocess.STDOUT)
        start=time.monotonic();check=0
        while proc.poll() is None:
            for pid in occupancy(label+f'-during-{check}'):
                own=proc.pid in ancestors(pid)
                try:command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
                except FileNotFoundError:command='exited before ownership check'
                evidence.append(dict(time_s=time.monotonic()-start,pid=pid,own=own,command=command))
                if not own:invalid.append(pid)
            check+=1
            if time.monotonic()-start>900:
                proc.terminate();proc.wait();raise TimeoutError(label)
            time.sleep(2)
        if proc.returncode:raise RuntimeError((label,proc.returncode))
    # Only known children can explain post-profile cleanup. Unknown is invalid.
    for pid in occupancy(label+'-after'):
        if not any(r['pid']==pid and r['own'] for r in evidence):invalid.append(pid)
    (a.output/(label+'-processes.json')).write_text(json.dumps(evidence,indent=2))
    tasks=[]
    for path in profile.rglob('op_summary_*.csv'):
        tasks+=list(csv.DictReader(path.open()))
    mode='full' if a.full else 'h'
    old=[r for r in tasks if r.get('Op Name')=='chunk_kda_c32_replay_'+mode]
    new=[r for r in tasks if r.get('Op Name')=='chunk_kda_c32_replay_'+mode+'_bulk']
    assert len(old)==15 and len(new)==8,(len(old),len(new))
    mapping={(r['Device_id'],r['Block Num'],r['Mix Block Num']) for r in old+new}
    assert len(mapping)==1,mapping
    def stats(rs):
        v=[float(r['Task Duration(us)']) for r in rs]
        return dict(samples_us=v,median_us=statistics.median(v),min_us=min(v),max_us=max(v))
    row=dict(case=label,old=stats(old[3:8]),bulk=stats(new[3:8]),old_again=stats(old[10:15]),
        mapping=list(mapping)[0],valid=not invalid,unknown_or_external_pids=invalid)
    row['bulk_over_old']=row['bulk']['median_us']/row['old']['median_us']
    row['bulk_over_old_again']=row['bulk']['median_us']/row['old_again']['median_us']
    if a.slots:
        selected=[r for r in tasks if r.get('Op Name')=='chunk_kda_c32_replay_'+mode+'_slots']
        assert len(selected)==8,('slots count',len(selected))
        assert {(r['Device_id'],r['Block Num'],r['Mix Block Num']) for r in selected}==mapping
        row['slots']=stats(selected[3:8])
        row['slots_over_old']=row['slots']['median_us']/row['old']['median_us']
        row['slots_over_a_only']=row['slots']['median_us']/row['bulk']['median_us']
        row['slots_over_old_again']=row['slots']['median_us']/row['old_again']['median_us']
    if a.full:
        row['other_modes']={}
        names=('ho','ho_bulk','h','h_bulk')+(('ho_slots','h_slots') if a.slots else ())
        for name in names:
            selected=[r for r in tasks if r.get('Op Name')=='chunk_kda_c32_replay_'+name]
            assert len(selected)==8,(name,len(selected))
            assert {(r['Device_id'],r['Block Num'],r['Mix Block Num']) for r in selected}==mapping
            row['other_modes'][name]=stats(selected[3:8])
        c64=[]
        for suffix in ('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize'):
            selected=[r for r in tasks if r.get('Op Name','').endswith('_'+suffix+'_'+suffix)]
            assert len(selected)==7,(suffix,len(selected))
            s=stats(selected[2:7]);row['other_modes'][suffix]=s;c64.append(s['samples_us'])
        values=[sum(v) for v in zip(*c64)]
        row['c64_full']=dict(samples_us=values,median_us=statistics.median(values),
                            min_us=min(values),max_us=max(values))
        row['c64_over_bulk']=row['c64_full']['median_us']/row['bulk']['median_us']
        row['bulk_over_c64']=1/row['c64_over_bulk']
        if a.slots:
            row['c64_over_slots']=row['c64_full']['median_us']/row['slots']['median_us']
            row['slots_over_c64']=1/row['c64_over_slots']
    rows.append(row);(a.output/'summary.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(row),flush=True)
    if invalid:raise RuntimeError('External/unknown process during '+label)
