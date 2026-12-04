"""Recompute statistics from raw Task Duration rows, excluding warmups."""
import csv
import json
from pathlib import Path
import statistics as st
import sys

root=Path(sys.argv[1])
rows=[]
def stats(v):
    return dict(samples=v,median=st.median(v),min=min(v),max=max(v))
for path in sorted(root.glob('h*-t*-*')):
    if not path.is_dir(): continue
    tasks=[]
    for f in path.rglob('op_summary_*.csv'):
        tasks.extend(csv.DictReader(f.open()))
    if not tasks: continue
    measurements={}
    mapping=set()
    for mode in ('full','ho','h','prepare'):
        selected=[r for r in tasks if r['Op Name']=='chunk_kda_c32_replay_'+mode]
        assert len(selected)==(15 if mode=='full' else 8),(path,mode,len(selected))
        measurements[mode]=stats([float(x['Task Duration(us)']) for x in selected[3:8]])
        assert all(int(x['Block Num'])==int(selected[0]['Block Num']) for x in selected)
        mapping.update((x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in selected)
        if mode=='full':
            measurements['full_again']=stats([float(x['Task Duration(us)']) for x in selected[10:15]])
    assert len(mapping)==1,('FULL/HO/H/Prepare mapping differs',path,mapping)
    baseline=[]
    for suffix in ('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize'):
        selected=[r for r in tasks if r['Op Name'].endswith('_'+suffix+'_'+suffix)]
        assert len(selected)==7,(path,suffix,len(selected))
        v=[float(x['Task Duration(us)']) for x in selected[2:7]]
        measurements[suffix]=stats(v)
        baseline.append(v)
    measurements['c64_full']=stats([sum(x) for x in zip(*baseline)])
    full,ho,h=(measurements[m]['median'] for m in ('full','ho','h'))
    rows.append(dict(case=path.name,measurements=measurements,
        device_block_mix=list(next(iter(mapping))),
        online_prepare_increment_us=full-ho,output_increment_us=ho-h,
        c64_over_full=measurements['c64_full']['median']/full,
        c64_over_h=measurements['c64_full']['median']/h))
(root/'corrected-task-summary.json').write_text(json.dumps(rows,indent=2))
for r in rows:
    print(r['case'],*[round(r['measurements'][m]['median'],3) for m in
        ('full','ho','h','prepare','c64_full','ChunkFwdH')])
