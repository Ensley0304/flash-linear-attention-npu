"""Extract source-address-qualified overlap from a completed component trace.

This is a simulator instruction timeline of the three-iteration matrix/slot
probe, not full H, hardware busy, or production operator latency.
"""
import json
from pathlib import Path
import re
import sys
root=Path(sys.argv[1]);trace=json.loads((root/'core0.cubecore0/trace.json').read_text())
events=[x for x in trace['traceEvents'] if x.get('ph')=='X']
mm=sorted([x for x in events if x['pid']==40 and x['name']=='MMAD'],key=lambda x:x['ts'])
loads=[x for x in events if x['pid']==50 and x['name']=='LOAD_2D']
fix=[x for x in events if x['pid']==80 and x['name']=='FIX_L0C_TO_DST']
assert len(mm)==15 and len(fix)==33,(len(mm),len(fix))
def address(event,operand):
    match=re.search(r'\b'+operand+r':(?:X\d+=)?(0x[0-9a-fA-F]+|0)',event['args']['detail'])
    return int(match[1],0) if match else None
def simplified(event):
    return dict(start_us=event['ts'],end_us=event['ts']+event['dur'],pc=event['args']['pc_addr'],
                detail=event['args']['detail'])
def overlapping(a,b):return min(a['ts']+a['dur'],b['ts']+b['dur'])-max(a['ts'],b['ts'])
rows=[]
yl1=sorted([x for x in fix if 'Dst:L1' in x['args']['detail']],key=lambda x:x['ts'])
for iteration in range(3):
    d,e,y,delta,o=mm[iteration*5:(iteration+1)*5]
    pairs=[]
    groups=[('D_M__Kres_MTE1',d,[x for x in loads if 'Dst:L0A' in x['args']['detail']
        and address(x,'XD')==0x4000]),
        ('D_M__E_input_MTE1',d,[x for x in loads if 'Dst:L0A' in x['args']['detail']
        and address(x,'XD') in (0x2000,0x3000)]),
        ('E_M__D_FIX',e,[x for x in fix if address(x,'XN')==0x8000]),
        ('Delta_M__O_input_MTE1',delta,[x for x in loads if 'Dst:L0A' in x['args']['detail']
        and address(x,'XD') in (0x6000,0x6400) and address(x,'XN') in (0x19000,0x19200,0x19800,0x19a00)]),
        ('O_M__Delta_FIX',o,[x for x in fix if address(x,'XN')==0x10000])]
    for label,compute,others in groups:
        for other in others:
            span=overlapping(compute,other)
            if span>1e-9:pairs.append(dict(window=label,overlap_us=span,
                compute=simplified(compute),independent=simplified(other)))
    yfix=yl1[iteration*8:(iteration+1)*8]
    last_y_store=max(x['ts']+x['dur'] for x in yfix)
    next_load=min(x['ts'] for x in loads if x['ts']>=yfix[0]['ts'])
    assert next_load>=last_y_store,(iteration,'L1 load crossed unfinished Y FIX')
    rows.append(dict(iteration=iteration,mmad=[simplified(x) for x in (d,e,y,delta,o)],overlap=pairs,
        y_l1_exclusion=dict(last_fix_end_us=last_y_store,next_load_start_us=next_load)))
assert any(p['window']=='D_M__Kres_MTE1' for row in rows for p in row['overlap'])
assert any(p['window']=='O_M__Delta_FIX' for row in rows for p in row['overlap'])
output=dict(scope='completed component probe simulator only, 3 iterations, not full H',
    dynamic_instruction_events=dict(mmad=len(mm),load=len(loads),fix=len(fix)),iterations=rows,
    warning='Instruction model intervals, not hardware busy or full-operator speedup; do not sum overlapping pairs')
Path(sys.argv[2]).write_text(json.dumps(output,indent=2)+'\n',newline='\n')
for row in rows:print(row['iteration'],[(p['window'],round(p['overlap_us'],6)) for p in row['overlap']])
