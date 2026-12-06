#!/usr/bin/env python3
"""A finite real multi-T public job in one owned context; strict full raw audit.

Each case still computes fresh original CPU FP64, uploads only the seven raw
inputs and uses the unchanged case508 comparator. Contexts are never reset.
This also tests reuse when T/cu/family change between successive requests.
"""
import argparse,csv,datetime,hashlib,json,os,re,shlex,shutil,subprocess,sys,time
from pathlib import Path
from selected_contract import ROOT

def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('matrix','python','expected-package','output','input-bank'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--child',action='store_true');a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    matrix=json.loads(a.matrix.read_text());assert len({c['id'] for c in matrix})==len(matrix)
    scripts=Path(__file__).parent
    if a.child:
        import validate_public_dynamic as validator
        completed=[];starttick=Path('/proc/self/stat').read_text().split(') ')[1].split()[19]
        for case in matrix:
            out=a.output/case['id'];out.mkdir();write(out/'case.json',case)
            os.environ['KDA_A3_C32_NATIVE']='0' if case.get('disable_native') else '1'
            sys.argv=[str(scripts/'validate_public_dynamic.py'),'--case-json',str(out/'case.json'),'--expected-package',str(a.expected_package),'--output',str(out/'accuracy'),'--input-bank',str(a.input_bank)]
            write(a.output/'status.json',dict(stage=case['id'],PID=os.getpid(),starttick=starttick,completed=completed))
            print('SEQUENCE_CASE_START',case['id'],flush=True);validator.main()
            completed.append(case['id']);print('SEQUENCE_CASE_COMPLETE',case['id'],flush=True)
        write(a.output/'status.json',dict(stage='complete',PID=os.getpid(),starttick=starttick,completed=completed));return
    assert os.environ.get('OMP_NUM_THREADS')==os.environ.get('MKL_NUM_THREADS')=='1'
    for name in ('run_public_dynamic_sequence.py','validate_public_dynamic.py','public_dynamic_analysis.py','public_dynamic_canary.py','public_dynamic_rejections.py','analyze_public_dynamic_sequence.py'):shutil.copyfile(scripts/name,a.output/name)
    observations=[];idle={};began=time.monotonic();selector=None
    while selector is None:
        text=subprocess.check_output(['npu-smi','info'],text=True);now=time.monotonic()
        occupied={2*int(c)+int(k) for c,k,pid in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',text,re.M)}
        for v in range(16):
            if v in occupied:idle.pop(v,None)
            elif v not in idle:idle[v]=now
        observations.append(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),occupied=sorted(occupied)))
        selector=next((v for v in (2,4,6,8,10,12,14,1,3,5,7,9,11,15) if v in idle and now-idle[v]>=5.),None)
        if now-began>600:raise RuntimeError('no stably idle chip; no context opened')
        if selector is None:time.sleep(.5)
    write(a.output/'availability.json',dict(observations=observations,scope='read-only observation; no reservation; excludes0/13'))
    os.environ['ASCEND_RT_VISIBLE_DEVICES']=str(selector)
    wrapper=a.output/'python.sh';wrapper.write_text('#!/bin/bash\nexec '+shlex.quote(str(a.python))+' "$@"\n')
    command=['bash',str(wrapper),str(Path(__file__).resolve()),'--child','--matrix',str(a.matrix),'--python',str(a.python),'--expected-package',str(a.expected_package),'--output',str(a.output/'cases'),'--input-bank',str(a.input_bank)]
    write(a.output/'launch.json',dict(command=command,selector=selector,identity={k:subprocess.check_output([k],text=True).strip() for k in ('hostname','whoami','pwd')}))
    sys.path.insert(0,str(ROOT/'tests'));from c32_profile_guard import collect,interference
    print('SEQUENCE_START',len(matrix),'cases selector',selector,flush=True)
    audit=collect(command,a.output/'profile',selector//2,selector%2,timeout=2400,profiler_options=['--task-time=l0','--ai-core=off'])
    from analyze_public_dynamic_sequence import process
    process(a.output,matrix,a.expected_package,a.output/'analysis-ordered')

if __name__=='__main__':main()
