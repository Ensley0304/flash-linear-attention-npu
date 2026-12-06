#!/usr/bin/env python3
"""Finite frozen short/long FULL diagnostics for the dynamic T family policy."""
import argparse,csv,hashlib,json,os,re,shlex,shutil,statistics,subprocess,sys,time
from pathlib import Path
from selected_contract import ROOT

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('public-root','frozen-builds','baseline-build','python','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True);scripts=Path(__file__).parent
    for name in ('run_family_diagnostics.py','measure_dynamic_families.py'):shutil.copyfile(scripts/name,a.output/name)
    wrapper=a.output/'python.sh';wrapper.write_text('#!/bin/bash\nexec '+shlex.quote(str(a.python))+' "$@"\n')
    sys.path.insert(0,str(ROOT/'tests'));from c32_profile_guard import collect,interference
    completed=[]
    for h,kind in ((4,'dense'),(4,'cu'),(8,'cu')):
        for t in (12288,24576,65536):
            cid=f'h{h}-t{t}-'+('varlen' if kind=='cu' else 'dense');out=a.output/cid;out.mkdir()
            text=subprocess.check_output(['npu-smi','info'],text=True)
            occupied={2*int(c)+int(k) for c,k,pid in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',text,re.M)}
            selector=next((v for v in (2,4,6,8,10,12,14,1,3,5,7,9,11,15) if v not in occupied),None)
            assert selector is not None,'no idle chip; no context opened'
            (out/'availability.txt').write_text(text);os.environ['ASCEND_RT_VISIBLE_DEVICES']=str(selector)
            command=['bash',str(wrapper),str(scripts/'measure_dynamic_families.py'),'--public-case',str(a.public_root/cid),'--short-build',str(a.frozen_builds/f'h{h}-{kind}-short'),'--long-build',str(a.frozen_builds/f'h{h}-{kind}-long'),'--baseline-build',str(a.baseline_build),'--output',str(out/'accuracy')]
            write(out/'launch.json',dict(command=command,selector=selector));print('FAMILY_START',cid,selector,flush=True)
            audit=collect(command,out/'profile',selector//2,selector%2,profiler_options=['--task-time=l0','--ai-core=off'])
            r=json.loads((out/'accuracy/result.json').read_text());foreign=interference(audit,r['calls']);write(out/'guard.json',dict(foreign=foreign,original_plus_minus_2seconds=True));assert not foreign
            paths=list((out/'profile').rglob('op_summary_*.csv'));assert len(paths)==1
            with paths[0].open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
            assert len(rows)==len(r['calls'])==44
            samples={i:[] for i in range(6)}
            for row,call in zip(rows,r['calls']):
                identity=r['identities'][call['family']];assert row['Op Name']==identity['entry']
                assert (row['Block Num'],row['Mix Block Num'])==('20','40')
                start=float(row['Task Start Time(us)']);duration=float(row['Task Duration(us)'])
                assert call['begin_unix_ns']/1000<=start and start+duration<=call['end_unix_ns']/1000
                if '-sample-' in call['label']:samples[int(call['label'].split('-')[1])].append(duration)
            groups=[]
            for i,values in samples.items():
                assert len(values)==5;groups.append(dict(index=i,family='short' if i%2==0 else 'long',samples_us=values,median_us=statistics.median(values)))
            v=[g['median_us'] for g in groups];ratios=[v[0]/v[1],v[2]/v[1],v[4]/v[3],v[4]/v[5]]
            row=dict(case=cid,physical_chip=selector,groups=groups,short_over_long=ratios,precision={k:x['pass_original_mixed'] for k,x in r['precision'].items()},identities=r['identities'],raw_tasks=len(rows),all_raw_tasks_accounted=True,guard_pass=True,scope='frozen private FULL family-policy diagnostic; not public acceptance')
            write(out/'summary.json',row);completed.append(row);write(a.output/'summary.json',completed)
            print('FAMILY_COMPLETE',cid,json.dumps(dict(short_over_long=ratios,precision=row['precision'])),flush=True)

if __name__=='__main__':main()
