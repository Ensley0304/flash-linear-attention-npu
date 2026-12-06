#!/usr/bin/env python3
"""Finite guarded S2/experimental/C64 migration; every profiling task is retained."""
import argparse,datetime,json,os,re,shlex,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('matrix','python','expected-package','expected-experimental','output','sdk-key-map'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--physical-chip',type=int,choices=[i for i in range(1,16) if i!=13])
    a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    matrix=json.loads(a.matrix.read_text())
    assert os.environ['OMP_NUM_THREADS']==os.environ['MKL_NUM_THREADS']=='1'
    observations=[];idle={};began=time.monotonic();selector=None
    while selector is None:
        text=subprocess.check_output(['npu-smi','info'],text=True);now=time.monotonic()
        occupied={2*int(c)+int(k) for c,k,pid in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',text,re.M)}
        for v in range(16):
            if v in occupied:idle.pop(v,None)
            elif v not in idle:idle[v]=now
        observations.append(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),occupied=sorted(occupied)))
        candidates=(a.physical_chip,) if a.physical_chip is not None else (2,4,6,8,10,12,14,1,3,5,7,9,11,15)
        selector=next((v for v in candidates if v in idle and now-idle[v]>=5.),None)
        if now-began>60:
            (a.output/'availability.json').write_text(json.dumps(observations,indent=2)+'\n')
            (a.output/'external-block.json').write_text(json.dumps(dict(reason='no stably idle chip',context_opened=False),indent=2)+'\n')
            raise RuntimeError('no stably idle chip; no context opened')
        if selector is None:time.sleep(.5)
    (a.output/'availability.json').write_text(json.dumps(observations,indent=2)+'\n')
    os.environ['ASCEND_RT_VISIBLE_DEVICES']=str(selector)
    wrapper=a.output/'python.sh'
    wrapper.write_text('#!/bin/bash\nunset FLA_NPU_DISABLE_PTH ASCEND_CUSTOM_OPP_PATH FLA_NPU_OPP_PATH FLA_NPU_EXPERIMENTAL_OPP_PATH FLA_NPU_STABLE_LIB\n'+shlex.quote(str(a.python))+' "$@"\nstatus=$?\nprintf \'%s\\n\' "$status" > '+shlex.quote(str(a.output/'application-exit-code.txt'))+'\nexit "$status"\n')
    command=['bash',str(wrapper),str(Path(__file__).with_name('validate_public_migration.py')),
        '--matrix',str(a.matrix),'--expected-package',str(a.expected_package),'--expected-experimental',str(a.expected_experimental),'--output',str(a.output/'cases')]
    (a.output/'launch.json').write_text(json.dumps(dict(command=command,selector=selector,
        identity={k:subprocess.check_output([k],text=True).strip() for k in ('hostname','whoami','pwd')}),indent=2)+'\n')
    import sys
    sys.path.insert(0,str(ROOT/'tests'));from c32_profile_guard import collect
    options=['--task-time=l0','--ai-core=off']
    (a.output/'collection-mode.json').write_text(json.dumps(dict(formal_performance=True,options=options),indent=2)+'\n')
    audit=collect(command,a.output/'profile',selector//2,selector%2,timeout=1800,profiler_options=options)
    status=(a.output/'application-exit-code.txt').read_text().strip()
    if status!='0':
        (a.output/'invalid-batch.json').write_text(json.dumps(dict(reason='application exited nonzero',exit_code=status,formal_results_accepted=False),indent=2)+'\n')
        raise RuntimeError('application exited nonzero; inspect profile/profile.log; no result accepted')
    from analyze_migration import analyze
    analyze(a.output,matrix,a.expected_package,a.output/'analysis',a.sdk_key_map)
if __name__=='__main__':main()
