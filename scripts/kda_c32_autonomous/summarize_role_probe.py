#!/usr/bin/env python3
"""Keep off/trace/off perturbation separate from uninstrumented public speed."""
import argparse,collections,csv,json,statistics
from pathlib import Path
from decode_role_pmu import sha

def write_csv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stats-only',action='store_true',help='inspect actual counters in a rejected incomplete profile; never accept performance')
    a=p.parse_args()
    assert not a.output.exists();a.output.mkdir(parents=True)
    import torch
    result=json.loads((a.batch/'cases/result.json').read_text());assert result['precision_pass'] and result['all_output_workspace_stats_guards_unchanged']
    tensor=a.batch/'cases/actual-diagnostics.pt';assert sha(tensor)==result['tensor_file_sha256']
    saved=torch.load(tensor,map_location='cpu',weights_only=False)
    csvs=list((a.batch/'profile').rglob('op_summary_*.csv'));assert len(csvs)==1 or (not csvs and a.stats_only)
    tasks=[]
    if csvs:
        with csvs[0].open(encoding='utf-8-sig',newline='') as f:tasks=list(csv.DictReader(f))
    cursor=0;assign=[];calls=[]
    for index,c in enumerate(result['calls']):
        if not tasks:
            calls.append(dict(c,kernel_us=None));continue
        if c['label'].endswith('warm-0') and c['mode']!='public':
            # Three explicit NPU fill_ calls precede each private group.
            # These are setup tasks, retained separately, never dropped.
            for j in range(3):
                row=tasks[cursor];assert 'Fill' in row['Op Name'],row
                assign.append(dict(raw_index=cursor,assignment='poison/setup-fill',call_index=None,op_name=row['Op Name'],kernel_us=float(row['Task Duration(us)'])));cursor+=1
        row=tasks[cursor];name=row['Op Name']
        expected='KdaC32CoreH8CuLong' if c['mode']=='public' else 'kda_c32_role_'+c['mode']
        assert name.endswith(expected),(name,expected)
        entry=dict(raw_index=cursor,assignment='complete-'+c['mode'],call_index=index,op_name=name,kernel_us=float(row['Task Duration(us)']))
        assign.append(entry);cursor+=1;calls.append(dict(c,**entry))
    assert cursor==len(tasks),('unassigned tasks',cursor,len(tasks))
    groups=[]
    for group,mode in enumerate(('public','off','trace','off','public')):
        rows=[c for c in calls if c['label'].startswith(f'group-{group}-sample-')];assert len(rows)==5
        groups.append(dict(group=group,mode=mode,kernel_samples_us=[r['kernel_us'] for r in rows],wall_samples_us=[r['wall_us'] for r in rows],
            kernel_median_us=statistics.median(r['kernel_us'] for r in rows) if tasks else None,wall_median_us=statistics.median(r['wall_us'] for r in rows)))
    actors=[];waits=[]
    kinds=('FactorInput','ScoreReady','ConsumerFactor','GammaReady','SolveReady','RecordFree')
    for record in saved['stats']:
        call_index=record['call_index'];call=result['calls'][call_index];s=record['stats'];assert tuple(s.shape)==(60,96)
        for actor,row in enumerate(s.tolist()):
            r=dict(call_index=call_index,label=call['label'],mode=call['mode'],storage_actor=actor,core_type=row[2],
                logical_actor=row[3],logical_group=row[4],logical_lane=row[5],raw_hardware_core_register=row[6],
                role={1:'score-AIC',2:'state-output-AIC',3:'Prepare-Solve-AIV'}[row[7]],jobs=row[8],
                begin_tick=row[9],before_initial_sync_tick=row[10],after_initial_sync_tick=row[11],body_done_tick=row[12],after_drain_tick=row[13],
                initialize_ticks=row[10]-row[9],initial_sync_ticks=row[11]-row[10],body_ticks=row[12]-row[11],drain_ticks=row[13]-row[12],
                future_sample_probes=row[80],future_sample_hits=row[81],future_sample_misses=row[82],future_prepared_all=row[83],future_probe_sample_ticks=row[84],future_probe_sample_max_ticks=row[85])
            assert all(r[k]>=0 for k in ('initialize_ticks','initial_sync_ticks','body_ticks','drain_ticks'))
            actors.append(r)
            if call['mode']=='trace':
                for kind,name in enumerate(kinds):
                    at=16+kind*6;event=56+kind*4
                    count,hit,miss,polls,ticks,max_ticks=row[at:at+6]
                    assert count==hit+miss and row[88+kind]>=count
                    if not row[88+kind]:assert count==ticks==0
                    waits.append(dict(call_index=call_index,label=call['label'],role=r['role'],logical_actor=r['logical_actor'],
                        raw_hardware_core_register=r['raw_hardware_core_register'],kind=name,all_wait_calls=row[88+kind],sampled_calls=count,
                        first_read_ready=hit,miss_samples=miss,poll_miss_reads=polls,sampled_wait_ticks=ticks,sampled_max_ticks=max_ticks,
                        max_task=row[event],max_chunk=row[event+1],max_slot=row[event+2],max_target_generation=row[event+3],
                        body_ticks=r['body_ticks'],sampled_wait_over_body=ticks/r['body_ticks'] if r['body_ticks'] else None))
    summary=[]
    for role in ('score-AIC','state-output-AIC','Prepare-Solve-AIV'):
        for kind in kinds:
            selected=[w for w in waits if w['role']==role and w['kind']==kind and '-sample-' in w['label']]
            count=sum(w['sampled_calls'] for w in selected)
            if not count:continue
            total=sum(w['all_wait_calls'] for w in selected)
            summary.append(dict(role=role,kind=kind,all_wait_calls=total,sampled_calls=count,first_read_ready=sum(w['first_read_ready'] for w in selected),
                miss_samples=sum(w['miss_samples'] for w in selected),poll_miss_reads=sum(w['poll_miss_reads'] for w in selected),
                sum_sampled_wait_ticks=sum(w['sampled_wait_ticks'] for w in selected),sampled_max_ticks=max(w['sampled_max_ticks'] for w in selected),
                caveat='five measured trace calls only; deterministic sparse samples; no extrapolation to unsampled waits'))
    if assign:write_csv(a.output/'all-raw-task-assignment.csv',assign)
    write_csv(a.output/'all-actors.csv',actors);write_csv(a.output/'all-sampled-waits.csv',waits)
    report=dict(groups=groups,wait_summary=summary,raw_task_count=len(tasks),complete_forward_calls=len(calls),setup_tasks=len(tasks)-len(calls) if tasks else None,all_raw_tasks_accounted=bool(tasks),
        stats_only_rejected_profile=a.stats_only,actual_tensor_file_sha256=sha(tensor),raw_csv=str(csvs[0]) if tasks else None,raw_csv_sha256=sha(csvs[0]) if tasks else None,private_build=result['private_build'],
        trace_over_off_kernel=groups[2]['kernel_median_us']/statistics.median([groups[1]['kernel_median_us'],groups[3]['kernel_median_us']]) if tasks else None,
        off_over_public_kernel=statistics.median([groups[1]['kernel_median_us'],groups[3]['kernel_median_us']])/statistics.median([groups[0]['kernel_median_us'],groups[4]['kernel_median_us']]) if tasks else None,
        formal_performance=False,clock='SYS_CNT raw ticks only; same actor differences only; never sum roles/pipes into makespan',
        mapping='raw get_coreid register recorded alongside actual logical actor; no assumption it equals PMU physical ID without separate proof',
        precision='whole original mixed and actual output uint8 equal frozen S1 and production; existing 26-case full precision is separate',
        sampling='chunk<2 or chunk%64==0; maxima sampled only; ready=true samples still include timestamp/poll overhead')
    (a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('raw_task_count','complete_forward_calls','setup_tasks','trace_over_off_kernel','off_over_public_kernel')}),flush=True)
if __name__=='__main__':main()
