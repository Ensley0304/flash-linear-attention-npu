"""Validate dynamic Vector command counts in the S0-only simulator, both AIVs."""
import argparse
import collections
import csv
import json
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();reports={}
for variant in ('old','ab'):
    lanes=[]
    for lane in (0,1):
        paths=list((a.root/f'sim-{variant}-v1').rglob(f'core0.veccore{lane}_instr_exe.csv'))
        assert len(paths)==1
        counts=collections.Counter()
        for row in csv.DictReader(paths[0].open()):counts[row['instr']]+=int(row['call_count'])
        assert counts['VSUB']==(192 if variant=='old' else 24)
        assert counts['VCADD']==counts['VSQRT']==counts['VBRCB']==(8 if variant=='old' else 4)
        assert counts['VEXP']==24  # gate + factor Exp; mathematical work unchanged
        lanes.append(dict(lane=lane,counts=dict(counts),source=str(paths[0])))
    reports[variant]=lanes
a.output.write_text(json.dumps(dict(variants=reports,jobs_per_AIV=2,
    scope='S0-only MIX component; no Cube/S1/S2/recurrence/credit; not a fused steady timeline',
    sub_repeat_work='192 two-repeat commands versus 24 sixteen-repeat commands per AIV; same384 repeats'),indent=2))
print('both AIVs: VSUB192->24, VCADD/VSQRT/VBRCB8->4, VEXP24 unchanged')
