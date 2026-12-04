"""Eight paired sessions; keep raw profiler data and occupancy evidence."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

p=argparse.ArgumentParser()
p.add_argument('--output',type=Path,required=True)
p.add_argument('--reference-dir',type=Path,required=True)
p.add_argument('--card',type=int,required=True)
p.add_argument('--chip',type=int,required=True)
p.add_argument('--skip-fp64',action='store_true',help='reuse existing same-input precision evidence')
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
rows=[]
def idle(label):
    r=subprocess.run(['npu-smi','info','-t','proc-mem','-i',str(a.card),'-c',str(a.chip)],capture_output=True,text=True,check=True)
    (a.output/(label+'-occupancy.txt')).write_text(r.stdout+r.stderr)
    if re.search(r'Process id:\s*\d+',r.stdout):
        raise RuntimeError(label+': occupied chip, invalidate row')
for h in (4,8):
    for t in (16384,131072):
        for varlen in (False,True):
            label=f'h{h}-t{t}-'+('varlen' if varlen else 'dense')
            idle(label+'-before')
            cmd=[sys.executable,'tests/check_chunk_kda_c32_replay.py',
                 '--directory','replay-build','--heads',str(h),'--tokens',str(t),
                 '--repeat','5','--result',str(a.output/(label+'.json')),'--c64']
            if not a.skip_fp64: cmd+=['--fp64-reference-dir',str(a.reference_dir)]
            if varlen: cmd+=['--varlen']
            elif h==4: cmd+=['--quartet']
            import shlex
            profile=a.output/label
            with (a.output/(label+'.log')).open('w') as log:
                subprocess.run(['msprof','--application='+shlex.join(cmd),
                    '--output='+str(profile),'--aic-metrics=PipeUtilization'],
                    stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
            idle(label+'-after')
            tasks=[]
            for f in profile.rglob('op_summary_*.csv'):
                with f.open() as stream: tasks+=list(csv.DictReader(stream))
            row=dict(case=label,measurements={})
            for mode in ('full','ho','h','prepare'):
                selected=[r for r in tasks if 'chunk_kda_c32_replay_'+mode == r.get('Op Name','')]
                samples=selected[3:8]
                if len(samples)!=5: raise RuntimeError((label,mode,len(selected)))
                values=[float(r['Task Duration(us)']) for r in samples]
                row['measurements'][mode]=dict(samples_us=values,median_us=statistics.median(values),
                    min_us=min(values),max_us=max(values),count=len(selected),
                    blocks=samples[0].get('Block Num'),mix=samples[0].get('Mix Block Num'))
                if mode=='full':
                    again=[float(r['Task Duration(us)']) for r in selected[10:15]]
                    row['measurements']['full_again_us']=again
            rows.append(row)
            (a.output/'task-summary.json').write_text(json.dumps(rows,indent=2))
            print(json.dumps(row),flush=True)
