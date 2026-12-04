"""Offline G1 audit: raw full-call samples, exact fields, objects and source."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import tarfile
from pathlib import Path
from c32_profile_guard import interference

p=argparse.ArgumentParser();p.add_argument('root',type=Path)
p.add_argument('--source-archive',type=Path);p.add_argument('--source-root',type=Path)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=a.root.resolve()
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def checkstats(actual,reported):
    assert len(actual)==5 and all(math.isfinite(x) and x>0 for x in actual)
    assert all(abs(x-y)<1e-9 for x,y in zip(actual,reported['samples_us']))
    assert abs(statistics.median(actual)-reported['median_us'])<1e-9
    # Python3.12 sum uses improved floating accumulation. This sub-picosecond
    # serialization allowance concerns C64 task sums, not performance gates.
    assert abs(min(actual)-reported['min_us'])<1e-9 and abs(max(actual)-reported['max_us'])<1e-9

rebuilt=read(root/'recompiled-object-receipt.json');assert len(rebuilt)==42
for name,digest in rebuilt.items():
    path=root/name;second=root/('rebuild-v3' if name.startswith('build-v1/') else 'selected-rebuild-v3')/Path(name).relative_to(Path(name).parts[0])
    assert sha(path)==sha(second)==digest
for name,item in read(root/'loaded-object-manifest.json').items():assert sha(root/item['archive_path'])==item['sha256'],name
# A/B affect online Prepare, not the replayed recurrence/output consumer.
for mode in ('h','ho','lag_h','lag_ho'):
    assert len({sha(root/'build-v1'/cfg/f'fixed8_{mode}.o') for cfg in ('old','a','b','ab')})==1
component=read(root/'component-v1.json');assert len(component['rows'])==20
assert all(x['all_fields_bytewise'] for x in component['rows'])
short=list((root/'short-v1').glob('*.json'));assert len(short)==40
assert all(read(x)['fixed8_output_state_prepared_bytewise'] for x in short)
manifest=read(root/'c64-manifest-check-v3.json');assert manifest['unchanged'] and manifest['files_checked']==120

stage=read(root/'full-v1/summary.json');raw_stage=[]
for path in (root/'full-v1/all-cases').rglob('op_summary_*.csv'):raw_stage+=list(csv.DictReader(path.open()))
stage_caps=[i for i,x in enumerate(raw_stage) if x['Op Name']=='chunk_kda_c32_replay_capture'];assert len(stage_caps)==len(stage['rows'])==8
for i,(row,cap) in enumerate(zip(stage['rows'],stage_caps)):
    assert row['valid']
    tasks=raw_stage[cap:stage_caps[i+1] if i+1<len(stage_caps) else len(raw_stage)]
    for name,key,offset in (('chunk_kda_c32_replay_full_bridge_dgl','old',3),('chunk_kda_c32_fixed8_full','candidate',3),('chunk_kda_c32_replay_full_bridge_dgl','old_again',10)):
        values=[float(x['Task Duration(us)']) for x in tasks if x['Op Name']==name]
        checkstats(values[offset:offset+5],row[key])
for cfg in ('old','a','b','ab'):
    values=[float(x['Task Duration(us)']) for x in raw_stage[:stage_caps[0]] if x['Op Name']==f'chunk_kda_c32_prepare_{cfg}_service']
    checkstats(values[2:7],stage['service'][cfg])

trace=read(root/'service-trace-ab-v3/trace.json');tr=read(root/'service-trace-ab-v3/summary.json')
assert trace['bridge_trace_matches_production'] and trace['prepare_service_suffix_bytewise'] and tr['valid']
decoded=read(root/'service-trace-ab-v3/trace.prepare-service.decoded.json')
assert len(decoded['producer_rows'])==32 and len(decoded['producer_AIC_rows'])==32 and len(decoded['consumer_rows'])==96
assert {(x['head'],x['lane'],x['chunk']) for x in decoded['producer_rows']}=={(h,c%2,c) for h in range(8) for c in (8,9,128,129)}
assert len({x['group'] for x in decoded['producer_rows']})==8

verified={};batches=(('eight-v3',11,False),('eight-h8-v4',0,False),('confirmation-v2',3,True))
for batch,skip,reverse in batches:
    report=read(root/batch/'summary.json');raw=[]
    for path in (root/batch/'all-cases').rglob('op_summary_*.csv'):raw+=list(csv.DictReader(path.open()))
    captures=[i for i,x in enumerate(raw) if x['Op Name']=='chunk_kda_c32_replay_capture']
    audits=read(root/batch/'processes.json')
    for row,cap in zip(report['rows'],captures[skip:]):
        case=row['case'];r=read(root/batch/(case+'.json'))
        assert row['valid'] and not interference(audits,r['timing_windows'])
        assert r['device_name']=='Ascend910_9362' and not r['timing_output_final_state']
        assert r['explicit_hardware_sync_base'] and r['prepare_output_state_bytewise'] and r['prepare_full_stream_bytewise']
        assert r['prepare_stream_records']==r['heads']*r['tokens']//32
        assert row['precision']['mixed_output']['result']
        assert row['precision']['output']['nonfinite']==row['precision']['state']['nonfinite']==0
        route=row['route'];oldname='chunk_kda_c32_replay_full' if route=='old' else f'chunk_kda_c32_replay_full_bridge_{route}'
        end=[i for i in range(cap,len(raw)) if raw[i]['Op Name'].endswith('_ChunkKdaFwdFinalize_ChunkKdaFwdFinalize')][6]
        tasks=raw[cap-1:end+1]
        old=[x for x in tasks if x['Op Name']==oldname]
        new=[x for x in tasks if x['Op Name']==f'chunk_kda_c32_prepare_ab_{route}_full']
        assert (len(old),len(new))==((8,15) if reverse else (15,8))
        varlen=case.endswith('varlen')
        expected='20' if r['heads']==8 and varlen else '16'
        assert {(x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in old+new}=={(r['physical_device_selector'],expected,str(2*int(expected)))}
        checkstats([float(x['Task Duration(us)']) for x in old[3:8]],row['old'])
        checkstats([float(x['Task Duration(us)']) for x in new[3:8]],row['candidate'])
        checkstats([float(x['Task Duration(us)']) for x in (new if reverse else old)[10:15]],row['candidate_again' if reverse else 'old_again'])
        c64=[]
        for name in ('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize'):
            group=[x for x in tasks[-21:] if x['Op Name'].endswith('_'+name+'_'+name)];assert len(group)==7
            c64.append([float(x['Task Duration(us)']) for x in group[2:7]])
        checkstats([sum(x) for x in zip(*c64)],row['c64_full'])
        receipt=read(root/'precision-original'/(case+'.json'));key='full' if route=='old' else f'bridge_{route}_full'
        assert receipt['loaded_objects'][key]['sha256']==r['loaded_objects'][key]['sha256']
        # Reused FP64 receipt is exact for a bytewise-equal result, not a claim
        # that CPU FP64 was rerun in every profiler session.
        if row['fresh_fp64']:assert r['prepare_precision']['mixed_output']['result']
        if reverse and r['heads']==8 and not varlen:
            pool=[x for x in tasks if x['Op Name']=='chunk_kda_c32_pool12'];assert len(pool)==8
            assert {(x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in pool}=={(r['physical_device_selector'],'20','40')}
            checkstats([float(x['Task Duration(us)']) for x in pool[3:8]],row['frozen_P12_reference'])
        verified.setdefault(case,{})['reverse' if reverse else 'forward']=row
assert len(verified)==8 and all(set(x)=={'forward','reverse'} for x in verified.values())
for row in read(root/'confirmation-v2/summary.json')['reverse_fixed']:
    assert row['valid'] and row['candidate']['median_us']<row['old']['median_us']
for row in read(root/'eight-h8-v4/summary.json')['lag_stack']:
    assert row['valid'] and row['lag_over_AB']>1

fallback={'h4-t16384-dense','h8-t131072-varlen'}
selection=[]
for case,pair in verified.items():
    r=pair['reverse'];pick='original' if case in fallback else 'AB'
    chosen=r['old'] if pick=='original' else r['candidate']
    best='frozen_P12' if 'frozen_P12_reference' in r else pick
    best_time=r.get('frozen_P12_reference',chosen)
    selection.append(dict(case=case,fixed_strategy=pick,fixed_us=chosen['median_us'],c64_us=r['c64_full']['median_us'],
        fixed_speedup=r['c64_full']['median_us']/chosen['median_us'],best_strategy=best,best_us=best_time['median_us'],
        best_speedup=r['c64_full']['median_us']/best_time['median_us'],MIX=r['MIX'],P=r['P'],C=r['C'],
        consumer_V=r['consumer_V'],longest_chunks=r['longest_chunks']))
sources=[]
if a.source_archive:
    with tarfile.open(a.source_archive) as archive:
        for member in archive.getmembers():
            if not member.isfile():continue
            digest=hashlib.sha256(archive.extractfile(member).read()).hexdigest()
            if a.source_root:assert sha(a.source_root/member.name)==digest,member.name
            sources.append(dict(path=member.name,sha256=digest))
a.output.write_text(json.dumps(dict(rows=verified,selection=selection,recompiled=rebuilt,source_files=sources,
    C64_manifest=manifest,component_patterns=20,component_version_launches=80,short_cases=40,stage=stage,
    trace_perturbation=tr['trace']['median_us']/tr['production']['median_us']-1,
    scope='same-row A3 chip;16forward/reverse rows, warm2/repeat5; task time, attention only',
    auxiliary_FP32_state='original strict mixed fails; finite/bytewise, not a passed formal state gate',
    replay_core='four H/HO objects unchanged across old/A/B/AB; no recurrence-only speedup claimed',
    goal1p8=all(x['best_speedup']>=1.8 for x in selection)),indent=2))
print('verified42 rebuilt objects,80 component launches,40 short cases,16 raw rows,120 C64 files; goal1.8 remains open')
