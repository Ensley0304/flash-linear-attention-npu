"""Offline evidence checks; no NPU execution and no new numerical threshold."""
import argparse
import csv
import json
from pathlib import Path
import re
import statistics

p=argparse.ArgumentParser()
p.add_argument('root',type=Path)
a=p.parse_args();root=a.root
core=json.loads((root/'core-b-v1/summary.json').read_text())
full=json.loads((root/'full-b-v1/summary.json').read_text())
assert len(core)==3 and len(full)==8
precision=[]
for directory,rows in (('core-b-v1',core),('full-b-v1',full)):
    for row in rows:
        assert row['valid'] and not row['unknown_or_external_pids'],row['case']
        assert row['mapping'][0]=='15'
        for mode in ('old','bulk','slots','old_again'):
            s=row[mode];v=s['samples_us'];assert len(v)==5
            assert (min(v),statistics.median(v),max(v))==(s['min_us'],s['median_us'],s['max_us'])
        data=json.loads((root/directory/(row['case']+'.json')).read_text())
        assert data['slot_h_state_bytewise'] and data['bytewise_state']
        assert data['explicit_hardware_sync_base'] and not data['timing_output_final_state']
        if directory=='full-b-v1':
            paths=list((root/directory/row['case']).rglob('op_summary_*.csv'))
            assert len(paths)==1
            raw=list(csv.DictReader(paths[0].open(encoding='utf-8-sig')))
            measured=('full','full_bulk','full_slots','full','ho','ho_bulk','ho_slots','h','h_bulk','h_slots')
            expected=[f'chunk_kda_c32_replay_{m}' for m in measured for _ in range(7)]
            c64names=[f'aclnnChunkKdaFwdV2_{m}_{m}' for _ in range(7) for m in
                      ('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize')]
            assert [x['Op Name'] for x in raw[-91:]]==expected+c64names,row['case']
            # Harness factor allocation/copy/equality tasks occur before timing.
            assert data['slot_full_output_state_bytewise'] and data['bytewise_timed_output']
            for field in ('fp64_output','fp64_state'):
                assert data[field]['nonfinite']==0,(row['case'],field,data[field])
            precision.append(dict(case=row['case'],output=data['fp64_output'],state=data['fp64_state'],
                                  status=data['precision_status']))
probe=json.loads((root/'probe-9-allpatterns.json').read_text())
assert len(probe)==16 and all(x['bytewise'] for x in probe)
short=list((root/'slots-short').glob('*.json'));assert len(short)==12
for path in short:
    v=json.loads(path.read_text());assert v['slot_h_state_bytewise']
for name in ('full-short-initial.json','full-short-quartet.json'):
    assert json.loads((root/name).read_text())['slot_full_output_state_bytewise']
confirmation=[]
if (root/'confirm-b-v1/summary.json').exists():
    confirmation=json.loads((root/'confirm-b-v1/summary.json').read_text())
    assert len(confirmation)==4
    for row in confirmation:
        assert row['valid'] and not row['unknown_or_external_pids']
        data=json.loads((root/'confirm-b-v1'/(row['case']+'.json')).read_text())
        assert data['slot_full_output_state_bytewise'] and data['slot_h_state_bytewise']
        assert data['explicit_hardware_sync_base'] and not data['timing_output_final_state']
        for key in ('old','slots','slots_again'):assert len(row[key]['samples_us'])==5
trace=[]
for folder,name in [('trace-b-v1',x) for x in ('short-q9','h4-long','h8-long')]+(
        [('trace-b-v2',x) for x in ('short-q9','h4-long','h8-long')] if (root/'trace-b-v2').exists() else []):
    meta=json.loads((root/folder/f'{name}.json').read_text())
    assert meta['slot_full_output_state_bytewise'] and meta['slot_h_state_bytewise']
    decoded=json.loads((root/folder/f'{name}.slots.decoded.json').read_text())
    for mode,records in decoded['modes'].items():
        keys=list(records[0]['observed_wait_ticks'])
        trace.append(dict(case=folder+'/'+name,mode=mode,records=len(records),
            local_observed_wait_median_ticks={key:statistics.median(x['observed_wait_ticks'][key] for x in records) for key in keys},
            warning='Sparse fence-perturbed observations, not busy or exact completion; no cross-core subtraction'))
# Only static instruction sites, not per-call dynamic instructions or cycles.
static={}
for path in (root/'disasm').glob('*.txt'):
    text=path.read_text()
    static[path.stem]={label:len(re.findall(pattern,text)) for label,pattern in (
        ('LOAD_L1_TO_L0_2D_including_transpose',r'\bLOAD_L1_TO_L0[AB]_2D(?:_TRANSPOSE)?\b'),('MMAD',r'\bMMAD\b'),('FIX_L0C_TO_OUT',r'\bFIX_L0C_TO_OUT\b'),
        ('SET_FLAG',r'\bSET_FLAG\.'),('WAIT_FLAG',r'\bWAIT_FLAG\.'))}
result=dict(core=core,full=full,confirmation=confirmation,precision=precision,trace=trace,static_instruction_sites=static,
    precision_scope='Bytewise against original V2, direct FP64 diagnostics; formal threshold undefined',
    acceptance='No case reaches 1.8x C64/fullC32; private opt-in only',
    hardware='Ascend910_9362, CANN 9.3.0.P009, physical15=NPU7/Chip1')
(root/'verified-report.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
print('PASS: 3 core rows, 8 full rows, 16 component cases, 12 short cases, FP64 nonfinite=0, trace bytewise')
print('Static sites:',static)
for row in precision:print(row['case'],row['output'],row['state'])
for row in trace:print(row['case'],row['mode'],row['records'],row['local_observed_wait_median_ticks'])
