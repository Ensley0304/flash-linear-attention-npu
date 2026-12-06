#!/usr/bin/env python3
"""Per-physical-core PMU: counters remain primary, no aggregate replication."""
import argparse,bisect,collections,csv,json,sqlite3,statistics
from pathlib import Path
from decode_role_pmu import sha

def csv_write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('batch','decoded','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    analysis=json.loads((a.batch/'analysis/summary.json').read_text());assert len(analysis['cases'])==1
    case=analysis['cases'][0];calls=case['calls']
    proof=json.loads((a.decoded/'decode-proof.json').read_text())
    with Path(proof['op_summary']).open(encoding='utf-8-sig',newline='') as f:ops=list(csv.DictReader(f))
    assert sha(proof['op_summary'])==proof['op_summary_sha256']
    assignment={}
    for i,c in enumerate(calls):
        for offset,index in enumerate(c['raw_row_indexes']):
            assert index not in assignment
            assignment[index]=(i,c,('Prepare','H','Finalize')[offset] if c['mode']=='C64' else 'Full')
    assert set(assignment)==set(range(len(ops)))
    bykey={(int(r['Stream ID']),int(r['Task ID'])):i for i,r in enumerate(ops)}
    profile=Path(proof['op_summary']).parent.parent
    info_path=next(profile.glob('device_*/info.json.*'));info=json.loads(info_path.read_text())['DeviceInfo'][0]
    hwts=float(info['hwts_frequency']);sample_path=next(profile.glob('device_*/sample.json'));sample=json.loads(sample_path.read_text())
    assert sample['ai_core_profiling_events']=='0x416,0x417,0x9,0x302,0xc,0x303,0x54,0x55'
    assert sample['aiv_profiling_events']=='0x8,0xa,0x9,0xb,0xc,0xd,0x54,0x55'
    freq_path=next(profile.glob('device_*/sqlite/freq.db'))
    with sqlite3.connect('file:'+str(freq_path)+'?mode=ro',uri=True) as db:freq=sorted(db.execute('select syscnt,freq from FreqParse'))
    stamp=[r[0] for r in freq]
    percore=[];grouped=collections.defaultdict(list)
    with (a.decoded/'per-block-raw.csv').open(newline='') as f:raw=list(csv.DictReader(f))
    for r in raw:
        op_index=bykey[int(r['stream_id']),int(r['task_id'])];call_index,c,stage=assignment[op_index]
        kind=int(r['core_type']);block=int(r['reported_block_id']);sub=int(r['reported_sub_block_id'])
        actor=block if kind==0 else 2*block+sub
        if stage=='Full':
            role=('score-AIC' if block<4 else 'state-output-AIC') if kind==0 else 'Prepare-Solve-AIV'
            jobs=8192 if role=='score-AIC' else (2560 if block<12 else 1536) if kind==0 else (820 if actor<8 else 819)
        else:role=stage+('-AIC' if kind==0 else '-AIV');jobs=None
        total=int(r['total_cycle']);start,end=int(r['raw_start']),int(r['raw_end'])
        assert end>=start and total>0
        first=bisect.bisect_right(stamp,start)-1;last=bisect.bisect_right(stamp,end)-1
        # Explicitly leave ramp/cross-frequency records unconverted. No clock
        # inferred from average task duration or maximum/mean core cycles.
        mhz=freq[first][1] if first>=0 and first==last else None
        counters=[int(r['pmu'+str(i)]) for i in range(8)]
        events=dict(MAC=counters[0]+counters[1],Scalar=counters[2],MTE1=counters[3],MTE2=counters[4],FIX=counters[5]) if kind==0 else dict(Vec=counters[0],MAC=counters[1],Scalar=counters[2],MTE1=counters[3],MTE2=counters[4],MTE3=counters[5])
        row=dict(op_index=op_index,call_index=call_index,call_label=c['label'],mode=c['mode'],stage=stage,role=role,
            core_type=kind,physical_core_id=int(r['physical_core_id']),logical_block=block,logical_subblock=sub,logical_actor=actor,
            expected_jobs=jobs,jobs_source='source-derived, corroborated separately by private diagnostic counters' if jobs is not None else 'not measured in C64; stage totals/source recorded separately',
            total_cycles=total,raw_start=start,raw_end=end,elapsed_hwts_us=(end-start)/hwts,
            stable_frequency_MHz=mhz,total_cycle_us=total/mhz if mhz else None)
        for name in ('Vec','MAC','Scalar','MTE1','MTE2','MTE3','FIX'):
            value=events.get(name);row[name+'_cycles']=value;row[name+'_busy_us']=value/mhz if value is not None and mhz else None
            row[name+'_ratio']=value/total if value is not None else None
        row['raw_file']=r['raw_file'];row['raw_byte_offset']=int(r['raw_byte_offset'])
        percore.append(row);grouped[op_index,role].append(row)
    assert len(percore)==proof['block_records']
    rolecalls=[]
    for (op_index,role),rows in sorted(grouped.items()):
        r=rows[0];duration=[x['elapsed_hwts_us'] for x in rows];longest=max(rows,key=lambda x:x['elapsed_hwts_us'])
        row={k:r[k] for k in ('op_index','call_index','call_label','mode','stage','role')}
        row.update(core_records=len(rows),physical_ids=sorted({x['physical_core_id'] for x in rows}),
            expected_jobs=sum(x['expected_jobs'] for x in rows) if r['expected_jobs'] is not None else None,
            elapsed_min_us=min(duration),elapsed_median_us=statistics.median(duration),elapsed_max_us=max(duration),
            longest_physical_id=longest['physical_core_id'],longest_logical_block=longest['logical_block'],longest_subblock=longest['logical_subblock'],
            sum_total_cycles=sum(x['total_cycles'] for x in rows),stable_clock_records=sum(x['stable_frequency_MHz'] is not None for x in rows))
        for name in ('Vec','MAC','Scalar','MTE1','MTE2','MTE3','FIX'):
            values=[x[name+'_cycles'] for x in rows];busy=[x[name+'_busy_us'] for x in rows]
            row[name+'_sum_cycles']=sum(values) if all(x is not None for x in values) else None
            row[name+'_busy_core_us']=sum(busy) if all(x is not None for x in busy) else None
            row[name+'_mean_busy_us']=row[name+'_busy_core_us']/len(rows) if row[name+'_busy_core_us'] is not None else None
        rolecalls.append(row)
    summaries=[]
    for mode,role in sorted({(r['mode'],r['role']) for r in rolecalls}):
        rows=[r for r in rolecalls if r['mode']==mode and r['role']==role and '-sample-' in r['call_label']]
        assert len(rows)==15
        stable=[r for r in rows if r['stable_clock_records']==r['core_records']]
        summary=dict(mode=mode,role=role,measured_calls=len(rows),stable_clock_calls=len(stable),core_records_per_call=rows[0]['core_records'],
            expected_jobs_per_call=rows[0]['expected_jobs'],longest_physical_counts=dict(collections.Counter(r['longest_physical_id'] for r in rows)),
            elapsed_median_core_us=statistics.median(r['elapsed_median_us'] for r in rows),elapsed_longest_median_us=statistics.median(r['elapsed_max_us'] for r in rows))
        for name in ('Vec','MAC','Scalar','MTE1','MTE2','MTE3','FIX'):
            # No silent dropping: converted medians cover stable-clock calls
            # only, and the exact count is explicit. All raw records are kept.
            v=[r[name+'_busy_core_us'] for r in stable if r[name+'_busy_core_us'] is not None]
            summary[name+'_busy_core_us_stable_median']=statistics.median(v) if v else None
            summary[name+'_mean_busy_us_stable_median']=statistics.median(v)/rows[0]['core_records'] if v else None
            v=[r[name+'_sum_cycles'] for r in rows if r[name+'_sum_cycles'] is not None]
            summary[name+'_sum_cycles_median']=statistics.median(v) if v else None
        summaries.append(summary)
    csv_write(a.output/'per-physical-core.csv',percore);csv_write(a.output/'role-by-call.csv',rolecalls)
    (a.output/'summary.json').write_text(json.dumps(dict(summary=summaries,task_count=len(ops),core_records=len(percore),
        physical_mapping='same hardware FFTS block record provides core_type/core_id and block_id/sub_block_id; no inferred physical=logical',
        event_sources=dict(AIC=sample['ai_core_profiling_events'],AIV=sample['aiv_profiling_events']),
        freq_samples=freq,hwts_MHz=hwts,info_sha256=sha(info_path),sample_sha256=sha(sample_path),freq_db_sha256=sha(freq_path),
        conversion='counter/frequency_MHz only for records without sampled frequency changes; elapsed raw HWTS ticks / actual hwts_MHz',
        formal_performance=False,pipe_overlap='busy_core_us is a sum of each pipe over cores, mean is divided by role count; never sum pipes/roles into makespan',
        limitations=['frequency transitions left unconverted; raw cycles always retained','C64 per-core job counts not instrumented','PMU busy includes scalar polling; not automatically useful work or bottleneck proof']),indent=2)+'\n')
    print(json.dumps(dict(tasks=len(ops),core_records=len(percore),roles=len(summaries))),flush=True)
if __name__=='__main__':main()
