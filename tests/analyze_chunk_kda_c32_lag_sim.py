"""Four supplied chunks: actual M/FIX/MTE1 order, not recurrent hardware time."""
import json
import re
import sys
from pathlib import Path

root, target = map(Path, sys.argv[1:3])
trace = json.loads((root/'core0.cubecore0/trace.json').read_text())
events = [x for x in trace['traceEvents'] if x.get('ph') == 'X']
mm = sorted([x for x in events if x['pid'] == 40 and x['name'] == 'MMAD'], key=lambda x:x['ts'])
loads = [x for x in events if x['pid'] == 50 and x['name'] == 'LOAD_2D']
fixes = [x for x in events if x['pid'] == 80 and x['name'] == 'FIX_L0C_TO_DST']
steps = len(mm)//5
assert steps == 4 and len(mm) == 20 and len(fixes) == 44, (len(mm),len(fixes))
sequence = []
for chunk in range(steps):
    sequence += [('D',chunk),('E',chunk)]
    if chunk:sequence += [('O',chunk-1)]
    sequence += [('Y',chunk),('Delta',chunk)]
    if chunk+1 == steps:sequence += [('O',chunk)]

def addr(e, operand):
    m = re.search(r'\b'+operand+r':(?:X\d+=)?(0x[0-9a-fA-F]+|0)', e['args']['detail'])
    return int(m[1],0) if m else None

def item(e):
    return dict(start_us=e['ts'], end_us=e['ts']+e['dur'], detail=e['args']['detail'], pc=e['args']['pc_addr'])

ordered = [dict(stage=stage,chunk=chunk,**item(e)) for (stage,chunk),e in zip(sequence,mm)]
pairs = []
for (stage,chunk),compute in zip(sequence,mm):
    candidates = []
    if stage == 'D':
        candidates += [('D_M__Kres_load',x) for x in loads if 'Dst:L0A' in x['args']['detail'] and addr(x,'XD')==0x4000]
        candidates += [('D_M__E_load',x) for x in loads if 'Dst:L0A' in x['args']['detail'] and addr(x,'XD') in (0x2000,0x3000)]
    if stage == 'E':
        candidates += [('E_M__D_FIX',x) for x in fixes if addr(x,'XN')==0x8000]
    if stage == 'O':
        candidates += [('O_M__D_FIX',x) for x in fixes if addr(x,'XN')==0x8000]
        candidates += [('O_M__Delta_FIX',x) for x in fixes if addr(x,'XN')==0x10000]
    for label,other in candidates:
        overlap = min(compute['ts']+compute['dur'],other['ts']+other['dur'])-max(compute['ts'],other['ts'])
        if overlap>1e-9:pairs.append(dict(window=label,chunk=chunk,overlap_us=overlap,compute=item(compute),independent=item(other)))
assert any(x['window']=='E_M__D_FIX' for x in pairs)
target.write_text(json.dumps(dict(scope='complete four-chunk supplied-matrix component; no recurrence/producer',
    dynamic_instruction_events=dict(mmad=len(mm),load=len(loads),fix=len(fixes)),
    ordered_mmad=ordered,overlap=pairs,
    warning='Simulator model intervals only; no claim of full operator steady-state or measured hardware busy'),indent=2))
print('four-chunk MMAD sequence',[(x['stage'],x['chunk']) for x in ordered])
print('overlap windows',[(x['window'],x['chunk'],round(x['overlap_us'],6)) for x in pairs])
