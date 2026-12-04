"""Decode sparse lane-local elapsed counters. No cross-lane subtraction."""
import argparse
import json
from pathlib import Path
import statistics as st
import struct

AIC={'wait_vec0':(0,2),'factor_load_issue':(2,3),'S3_state_load_D_complete':(3,4),
     'E_projection_complete':(4,5),'previous_O_complete':(5,6),'wait_Ccorr_MA':(6,7),
     'MA_copy_issue':(7,8),'corr_load_Y_complete':(8,9),'Delta_complete':(9,10),
     'current_O_notify':(10,11),'factor_prefetch_issue':(11,12),'wait_state':(12,13)}
AIV={'factor_acquire_metadata_issue':(0,2),'V_prefetch_issue':(2,3),'wait_D':(3,4),
     'D_load_Ccorr_store_complete':(4,5),'wait_solve':(5,6),'notify_free':(6,7),
     'wait_Delta':(7,8),'Delta_load_issue':(8,9),'state_update_issue':(9,10),
     'state_store_issue':(10,11),'state_store_issue_to_StateReady_issue':(11,12),
     'sampled_state_completion_fence':(14,15),
     'post_Delta_wait_issue_to_state_complete':(8,15)}
def diff(v,a,b): return (v[4+b]-v[4+a]) & 0xffffffff
def summarize(path):
    result=json.loads(path.read_text())
    blocks=result['blocks']; seqs=len(result['cu'])-1
    records_by_mode={}
    for mode,filename in result['trace_files'].items():
        raw=(path.parent/Path(filename).name).read_bytes()
        version=result.get('trace_layout_version',1)
        head_slots=result['heads'] if version==2 else 1
        assert len(raw)==seqs*head_slots*blocks*3*5*1024
        spans={}; records=[]; seen=set(); consumer_tasks=0
        for ordinal in range(len(raw)//1024):
            sample=ordinal%5; coordinate=ordinal//5
            lane=coordinate%3; coordinate//=3
            group=coordinate%blocks; coordinate//=blocks
            head_index=coordinate%head_slots; seq=coordinate//head_slots
            at=ordinal*1024
            v=[struct.unpack_from('<I',raw,at+(i//8)*128+(i%8)*4)[0] for i in range(32)]
            if v[0]!=0x52504c59: continue
            assert v[1]==seq
            if version==2: assert v[2]==head_index
            if group%2==0: continue  # producer trace is not a service-rate measurement
            identity=(seq,v[2],group,lane,sample)
            assert identity not in seen,identity
            seen.add(identity)
            if sample==4:
                consumer_tasks+=1
                spans[group,lane]=spans.get((group,lane),0)+diff(v,0,1)
            else:
                fields=AIC if lane==0 else AIV
                if lane==0 and mode.startswith('slot_'):
                    fields={key.replace('complete','issue'):ab for key,ab in AIC.items()}
                    for previous,current in (
                        ('S3_state_load_D_issue','state_copy_D_Kres_issue'),
                        ('E_projection_issue','E_issue_D_completion_observation'),
                        ('wait_Ccorr_MA','Ccorr_MA_acquire_mixed'),
                        ('Delta_issue','Y_completion_observation_and_Delta_issue')):
                        fields[current]=fields.pop(previous)
                    label=('Delta_O_completion_and_StateReady_observation' if result.get('slot_trace_observation_version',1)>=2
                           else 'Delta_O_completion_StateReady_observation_and_trace_dump')
                    fields[label]=fields.pop('wait_state')
                fields={k:ab for k,ab in fields.items() if max(ab)<14 or v[19]!=0}
                records.append(dict(seq=seq,head=v[2],chunk=v[3],group=group,lane=lane,
                    elapsed_ticks={k:diff(v,*ab) for k,ab in fields.items()}))
        value_shards=2 if result['quartet'] else 1
        expected_tasks=seqs*result['heads']*value_shards*3
        expected_samples=sum(sum(point<(end-start)//32 for point in (8,128,512,2048))
            for start,end in zip(result['cu'],result['cu'][1:]))*result['heads']*value_shards*3
        assert consumer_tasks==expected_tasks,('missing/overwritten task records',consumer_tasks,expected_tasks)
        assert len(records)==expected_samples,('missing/overwritten samples',len(records),expected_samples)
        consumers={k:v for k,v in spans.items() if k[0]%2==1}
        worst=max(consumers,key=consumers.get)
        filtered=[r for r in records if (r['group'],r['lane'])==worst]
        means={k:st.mean(r['elapsed_ticks'][k] for r in filtered) for k in filtered[0]['elapsed_ticks']}
        records_by_mode[mode]=dict(consumer_task_records=consumer_tasks,consumer_sample_records=len(records),
            task_span_ticks={f'g{g}l{l}':v for (g,l),v in spans.items()},
            longest_consumer=dict(group=worst[0],lane=worst[1],sum_task_span_ticks=consumers[worst],
                sparse_mean_elapsed_ticks=means),samples=records)
    output=dict(case=path.name,modes=records_by_mode,
        source_trace_layout_version=result.get('trace_layout_version',1),
        units='GetSystemCycle uint32 ticks; modular local differences only',
        warning='elapsed includes queue waits; instrumentation affects scheduling; not production timing')
    path.with_suffix('.decoded.json').write_text(json.dumps(output,indent=2))
    print(json.dumps({m:v['longest_consumer'] for m,v in records_by_mode.items()},indent=2))
if __name__=='__main__':
    import sys
    for arg in sys.argv[1:]: summarize(Path(arg))
