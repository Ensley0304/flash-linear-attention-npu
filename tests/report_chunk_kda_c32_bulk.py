"""Verify archived bulk-copy gates and join same-session results (no NPU work)."""
import hashlib
import json
from pathlib import Path
import re
import statistics as st
import sys

root=Path(sys.argv[1]);destination=Path(sys.argv[2])
archive=root/'bulk-l0-evidence.tar'
expected=(root/'bulk-l0-evidence.sha256').read_text().split()[0]
assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected,'archive SHA256'
source_expected=(root/'bulk-l0-evidence.sha256').read_text().splitlines()[1].split()[0]
assert hashlib.sha256((root/'source-bulk-l0-v1.tar').read_bytes()).hexdigest()==source_expected
core=json.loads((root/'core-sync-profiles/summary.json').read_text())
full=json.loads((root/'full-sync-profiles/summary.json').read_text())
assert len(core)==3 and len(full)==8
assert all(r['valid'] and not r['unknown_or_external_pids'] for r in core+full)
layout=json.loads((root/'layout-results.json').read_text())
assert len(layout)==24 and all(r['bytewise'] and r['nonfinite']==0 for r in layout)
short=[]
for path in sorted((root/'bulk-short').glob('*.json')):
    row=json.loads(path.read_text())
    assert row['bulk_h_state_bytewise'] and row['bytewise_state']
    short.append(dict(case=path.stem,initial=row['initial'],quartet=row['quartet']))
assert len(short)==12
for row in full:
    data=json.loads((root/'full-sync-profiles'/(row['case']+'.json')).read_text())
    assert data['bulk_full_output_state_bytewise'] and data['bulk_h_state_bytewise']
    assert data['explicit_hardware_sync_base'] and not data['timing_output_final_state']
    assert data['bytewise_timed_output']
    assert all(data[key]['nonfinite']==0 for key in ('fp64_output','fp64_state'))
    row['precision']={key:data[key] for key in ('fp64_output','fp64_state','precision_status')}
    for key in ('old','bulk','old_again','c64_full'):
        assert len(row[key]['samples_us'])==5
    row['retention']='experimental only; original fused route remains default'
trace={}
for path in sorted((root/'trace-comparison').glob('*.decoded.json')):
    raw=json.loads(path.read_text());modes={}
    status=json.loads(path.with_name(path.name.replace('.decoded.json','.json')).read_text())
    assert status['bytewise_output'] and status['bulk_full_output_state_bytewise']
    assert raw['source_trace_layout_version']==2
    for mode,data in raw['modes'].items():
        lanes={}
        for lane in (0,1,2):
            records=[r for r in data['samples'] if r['lane']==lane]
            fields=set.intersection(*(set(r['elapsed_ticks']) for r in records))
            spans={key:value for key,value in data['task_span_ticks'].items()
                   if int(re.fullmatch(r'g(\d+)l(\d+)',key)[2])==lane}
            worst=max(spans,key=spans.get)
            lanes[str(lane)]=dict(longest_logical_group_lane=worst,span_ticks=spans[worst],
                median_sampled_local_elapsed_ticks={field:st.median(
                    r['elapsed_ticks'][field] for r in records) for field in sorted(fields)})
        modes[mode]=lanes
    trace[path.stem]=modes
result=dict(base='5e7546ad; math/output-lag base 9afa2b23',device='A3 Ascend910_9362 Phy-ID15/NPU7 Chip1',
    cann='9.3.0.P009',private_abi='14 args, explicit hardware sync base on both sides',
    artifact_archive_sha256=expected,layout=layout,short=short,core=core,full=full,trace=trace,
    limitations=['FP64 formal threshold undefined; bytewise old/new equality is established',
        'Trace durations include waits and perturb scheduling; not production timings',
        'Trace group IDs are logical MIX groups, not captured hardware COREID',
        'No production route promoted; no double-head or slot pipeline implemented'])
destination.parent.mkdir(parents=True,exist_ok=True)
destination.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
for row in full:
    print(row['case'],*[round(row[key]['median_us'],3) for key in ('old','bulk','old_again','c64_full')],
          round(row['c64_over_bulk'],4),row['precision'])
for case,modes in trace.items():
    for mode in ('full','bulk_full','h','bulk_h'):
        fields=modes[mode]['0']['median_sampled_local_elapsed_ticks']
        print(case,mode,{key:fields[key] for key in ('wait_vec0','S3_state_load_D_complete',
            'wait_Ccorr_MA','corr_load_Y_complete','Delta_complete','wait_state')})
