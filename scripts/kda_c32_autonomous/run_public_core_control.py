#!/usr/bin/env python3
"""Finite guarded public old/new20 control; all raw profiling tasks retained."""
import argparse,datetime,json,os,re,shlex,subprocess,time
from pathlib import Path
from selected_contract import ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('matrix','python','expected-package','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--role-pmu',action='store_true',help='fixed H8/128K CU case; separate task-block PMU diagnosis')
    p.add_argument('--role-probe-build',type=Path,help='separate private off/trace/off full-forward diagnostics')
    p.add_argument('--physical-chip',type=int,choices=[i for i in range(1,16) if i!=13],help='still requires the unchanged idle/foreign-process guards')
    a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    matrix=json.loads(a.matrix.read_text())
    if a.role_pmu or a.role_probe_build:
        assert len(matrix)==1 and matrix[0]['heads']==8 and matrix[0]['tokens']==131072
        assert matrix[0]['cu']==[0,16384,49152,131072]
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
        if now-began>600:
            (a.output/'availability.json').write_text(json.dumps(observations,indent=2)+'\n')
            (a.output/'external-block.json').write_text(json.dumps(dict(reason='no stably idle chip',context_opened=False),indent=2)+'\n')
            raise RuntimeError('no stably idle chip; no context opened')
        if selector is None:time.sleep(.5)
    (a.output/'availability.json').write_text(json.dumps(observations,indent=2)+'\n')
    os.environ['ASCEND_RT_VISIBLE_DEVICES']=str(selector)
    wrapper=a.output/'python.sh'
    if a.role_probe_build:
        wrapper.write_text('#!/bin/bash\n'+shlex.quote(str(a.python))+' "$@"\nstatus=$?\nprintf \'%s\\n\' "$status" > '+shlex.quote(str(a.output/'application-exit-code.txt'))+'\nexit "$status"\n')
    else:wrapper.write_text('#!/bin/bash\nexec '+shlex.quote(str(a.python))+' "$@"\n')
    command=['bash',str(wrapper),str(Path(__file__).with_name('validate_public_core_control.py')),
        '--matrix',str(a.matrix),'--expected-package',str(a.expected_package),'--output',str(a.output/'cases')]
    if a.role_probe_build:
        assert not a.role_pmu,'PMU and sparse waits are separate experiments'
        command[2]=str(Path(__file__).with_name('validate_role_probe.py'))
        command+=['--build',str(a.role_probe_build)]
    (a.output/'launch.json').write_text(json.dumps(dict(command=command,selector=selector,
        identity={k:subprocess.check_output([k],text=True).strip() for k in ('hostname','whoami','pwd')}),indent=2)+'\n')
    import sys
    sys.path.insert(0,str(ROOT/'tests'));from c32_profile_guard import collect
    options=['--task-time=l0','--ai-core=on','--aic-mode=task-based','--task-block=all','--aic-metrics=PipeUtilization'] if a.role_pmu else ['--task-time=l0','--ai-core=off']
    (a.output/'collection-mode.json').write_text(json.dumps(dict(role_pmu=a.role_pmu,role_probe=bool(a.role_probe_build),formal_performance=not(a.role_pmu or a.role_probe_build),options=options),indent=2)+'\n')
    audit=collect(command,a.output/'profile',selector//2,selector%2,timeout=1800,profiler_options=options)
    if a.role_probe_build:
        from c32_profile_guard import interference
        assert (a.output/'application-exit-code.txt').read_text().strip()=='0','application did not exit cleanly'
        result=json.loads((a.output/'cases/result.json').read_text());assert not interference(audit,result['calls'])
        assert len(list((a.output/'profile').rglob('op_summary_*.csv')))==1,'missing or ambiguous raw task CSV'
        print('ROLE_PROBE_COMPLETE',len(result['calls']),flush=True);return
    from analyze_public_core_control import analyze
    analyze(a.output,matrix,a.expected_package,a.output/'analysis')
if __name__=='__main__':main()
