"""Recheck exact object, samples, fixed mapping, mixed gates and source archive."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import tarfile
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('root',type=Path)
p.add_argument('--source-archive',type=Path)
p.add_argument('--source-root',type=Path)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=a.root.resolve()
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
objects={path.name:sha(path) for path in (root/'fixed8-v1').glob('*.o')}
assert len(objects)==6
for name,digest in objects.items():assert sha(root/'fixed8-rebuild-v1'/name)==digest
short=list((root/'fixed8-short-a3').glob('*.json'));assert len(short)==10
for path in short:
    r=json.loads(path.read_text());assert r['fixed8_output_state_prepared_bytewise']
    for name,digest in objects.items():assert r['loaded_objects'][name[:-2]]['sha256']==digest
batch=root/'fixed8-eight-a3-phy7-v3'
rows=json.loads((batch/'summary.json').read_text());assert len(rows)==8
raw=[]
for path in (batch/'all-cases').rglob('op_summary_*.csv'):raw+=list(csv.DictReader(path.open()))
captures=[i for i,x in enumerate(raw) if x['Op Name']=='chunk_kda_c32_replay_capture'];assert len(captures)==8
for row,capture in zip(rows,captures):
    assert row['valid'] and not row['external_or_unknown_observations']
    assert row['precision']['mixed_output']['result']
    assert row['precision']['output']['nonfinite']==row['precision']['state']['nonfinite']==0
    result=json.loads((batch/(row['case']+'.json')).read_text())
    assert result['device_name']=='Ascend910_9362' and result['physical_device_selector']=='7'
    assert not result['timing_output_final_state']
    entry='chunk_kda_c32_fixed8_lag' if row['strategy']=='fixed8_lag' else 'chunk_kda_c32_replay_full' if row['strategy']=='old' else 'chunk_kda_c32_replay_full_bridge_'+row['strategy']
    end=[i for i in range(capture,len(raw)) if raw[i]['Op Name'].endswith('_ChunkKdaFwdFinalize_ChunkKdaFwdFinalize')][6]
    tasks=raw[capture-1:end+1]
    selected=[x for x in tasks if x['Op Name']==entry];assert len(selected)==8
    samples=[float(x['Task Duration(us)']) for x in selected[3:8]]
    assert samples==row['selected']['samples_us']
    assert statistics.median(samples)==row['selected']['median_us']
    if row['strategy']=='fixed8_lag':
        assert result['fixed8_output_state_prepared_bytewise']
        assert row['object_sha256']==objects['fixed8_lag.o']
        assert row['mapping']==['7','16','32']
        original=[x for x in tasks if x['Op Name']=='chunk_kda_c32_replay_full_bridge_dgl'];assert len(original)==15
        for key,offset in (('fixed_resource_baseline',3),('fixed_resource_baseline_again',10)):
            assert [float(x['Task Duration(us)']) for x in original[offset:offset+5]]==row[key]['samples_us']
    tail=tasks[-21:];c64=[]
    for name in ('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize'):
        group=[x for x in tail if x['Op Name'].endswith('_'+name+'_'+name)];assert len(group)==7
        c64.append([float(x['Task Duration(us)']) for x in group[2:7]])
    summed=[math.fsum(x) for x in zip(*c64)]
    # Python3.12 changed builtin sum's float accumulation. This is a
    # sub-picosecond serialization allowance, not an accuracy/timing gate.
    assert all(abs(x-y)<1e-9 for x,y in zip(summed,row['c64_full']['samples_us']))
    assert abs(statistics.median(summed)/statistics.median(samples)-row['c64_over_selected'])<1e-12
checks={}
for name in ('fixed8-full-a3-phy1','fixed8-reverse-a3-phy1'):
    report=json.loads((root/name/'summary.json').read_text());assert len(report)==2
    assert all(x['valid'] for x in report)
    checks[name]=report
manifest=json.loads((root/'c64-manifest-check-v1.json').read_text())
assert manifest['unchanged'] and manifest['files_checked']==120
sources=[]
if a.source_archive:
    with tarfile.open(a.source_archive) as archive:
        for member in archive.getmembers():
            if not member.isfile():continue
            digest=hashlib.sha256(archive.extractfile(member).read()).hexdigest()
            if a.source_root:assert sha(a.source_root/member.name)==digest,member.name
            sources.append(dict(path=member.name,sha256=digest))
a.output.write_text(json.dumps(dict(objects=objects,short_cases=len(short),rows=rows,paired=checks,
    c64_manifest=manifest,source_files=sources,
    fixed_mapping_lag_promoted=False,
    goal_1p8=all(x['c64_over_selected']>=1.8 for x in rows),
    auxiliary_fp32_final_state='strict mixed not passed in original baseline; model export disabled'),indent=2))
print('verified6 recompiled objects,10 short cases,8 complete calls,2 forward+reverse cases,120 C64 files')
