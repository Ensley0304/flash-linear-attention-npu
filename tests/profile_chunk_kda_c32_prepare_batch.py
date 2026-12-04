"""Fixed16-MIX old/A/B/AB FULL and separate S0 service, one NPU context."""
import argparse
import csv
import json
import os
import runpy
import statistics
import sys
from pathlib import Path
from c32_profile_guard import collect,interference

p=argparse.ArgumentParser()
for name in ('old','bulk','slots','bridges','batch','output'):
    p.add_argument('--'+name,type=Path,required=True)
p.add_argument('--worker',action='store_true');p.add_argument('--short',action='store_true')
p.add_argument('--reverse',action='store_true');p.add_argument('--configs',nargs='+',default=['old','a','b','ab'])
p.add_argument('--tokens',type=int,nargs='+',default=[131072,16384])
p.add_argument('--card',type=int,required=True);p.add_argument('--chip',type=int,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
cases=[(32*n,initial) for n in (1,2,3,5,9) for initial in (False,True)] if a.short else [(t,False) for t in a.tokens]
configs=list(reversed(a.configs)) if a.reverse else a.configs
runs=[(t,initial,config) for t,initial in cases for config in configs]
if a.worker:
    if not a.short:
        sys.argv=['prepare-component','--directory',str(a.batch),'--shim',str(a.old/'libreplay_acl.so'),
                  '--output',str(a.output/'service.json'),'--service']
        runpy.run_path('tests/check_chunk_kda_c32_prepare_batch.py',run_name='__main__')
    import check_chunk_kda_c32_replay as harness
    for tokens,initial,config in runs:
        label=f't{tokens}-'+('initial' if initial else 'zero')+'-'+config
        sys.argv=['prepare-batch','--directory',str(a.old),'--full-bulk-directory',str(a.bulk),
                  '--slot-directory',str(a.slots),'--bridge-directory',str(a.bridges),'--bridge-configs','dl','dgl',
                  '--fixed8-directory',str(a.batch/config),'--prepare-batch-compare','--pool-poison-check',
                  '--sync-base','--heads','8','--tokens',str(tokens),'--repeat','1' if a.short else '5',
                  '--result',str(a.output/(label+'.json'))]
        if initial:sys.argv+=['--initial']
        if a.reverse:sys.argv+=['--lag-reverse']
        print('BEGIN',label,flush=True);harness.main();print('END',label,flush=True)
    raise SystemExit(0)
assert not a.short,'short gate is --worker --short'
audit=collect([sys.executable,__file__,*sys.argv[1:],'--worker'],a.output,a.card,a.chip)
raw=[]
for path in (a.output/'all-cases').rglob('op_summary_*.csv'):raw+=list(csv.DictReader(path.open()))
captures=[i for i,x in enumerate(raw) if x['Op Name']=='chunk_kda_c32_replay_capture'];assert len(captures)==len(runs)
def stats(rows):
    v=[float(x['Task Duration(us)']) for x in rows];assert len(v)==5
    return dict(samples_us=v,median_us=statistics.median(v),min_us=min(v),max_us=max(v))
rows=[]
for n,(tokens,initial,config) in enumerate(runs):
    label=f't{tokens}-zero-'+config
    result=json.loads((a.output/(label+'.json')).read_text());assert result['fixed8_output_state_prepared_bytewise']
    tasks=raw[captures[n]:captures[n+1] if n+1<len(captures) else len(raw)]
    old=[x for x in tasks if x['Op Name']=='chunk_kda_c32_replay_full_bridge_dgl']
    new=[x for x in tasks if x['Op Name']=='chunk_kda_c32_fixed8_full']
    assert (len(old),len(new))==((8,15) if a.reverse else (15,8)),(label,len(old),len(new))
    mapping={(x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in old+new}
    assert mapping=={(os.environ['ASCEND_RT_VISIBLE_DEVICES'],'16','32')},mapping
    row=dict(case=label,config=config,old=stats(old[3:8]),candidate=stats(new[3:8]),mapping=list(mapping)[0],
             loaded_objects=result['loaded_objects'],external_or_unknown=interference(audit,result['timing_windows']))
    row['valid']=not row['external_or_unknown'];row['candidate_over_old']=row['candidate']['median_us']/row['old']['median_us']
    row['candidate_again' if a.reverse else 'old_again']=stats(new[10:15] if a.reverse else old[10:15])
    rows.append(row)
service_result=json.loads((a.output/'service.json').read_text())
service={}
for config in ('old','a','b','ab'):
    group=[x for x in raw[:captures[0]] if x['Op Name']==f'chunk_kda_c32_prepare_{config}_service']
    assert len(group)==(14 if config=='old' else 7),(config,len(group))
    service[config]=stats(group[2:7])
    if config=='old':service['old_again']=stats(group[9:14])
report=dict(rows=rows,service=service,service_external_or_unknown=interference(audit,service_result['rows'][0]['timing_windows']),
            service_scope='isolated S0,32 jobs per lane; not FULL/producer throughput')
(a.output/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
assert all(x['valid'] for x in rows),'interfered rows retained invalid'
