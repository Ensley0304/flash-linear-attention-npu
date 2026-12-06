#!/usr/bin/env python3
"""Guard one A2 functional batch and propagate application failure independently of msprof."""
import argparse,json,os,re,shlex,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'tests'))
from c32_profile_guard import collect

def main():
    p=argparse.ArgumentParser()
    for k in ('matrix','bank-proof','original-index','expected-experimental','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--physical-chip',type=int,choices=range(8),required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    observations=[]
    for i in range(11):
        text=subprocess.check_output(['npu-smi','info','-t','proc-mem','-i',str(a.physical_chip),'-c','0'],text=True)
        pids=re.findall(r'Process id:\s*(\d+)',text);observations.append(dict(time=time.monotonic(),pids=pids))
        (a.output/'availability.json').write_text(json.dumps(observations,indent=2))
        assert not pids,'chip occupied; no context opened'
        if i<10:time.sleep(.5)
    os.environ['ASCEND_RT_VISIBLE_DEVICES']=str(a.physical_chip)
    command=[sys.executable,str(Path(__file__).with_name('validate_a2_public.py'))]
    for k in ('matrix','bank-proof','original-index','expected-experimental'):command+=['--'+k,str(getattr(a,k.replace('-','_')))]
    command+=['--output',str(a.output/'cases')]
    status=a.output/'application-exit-code.txt'
    vendor=a.expected_experimental/'opp/vendors/fla_npu_experimental_transformer'
    wrapper=a.output/'application.sh'
    wrapper.write_text('#!/bin/bash\nunset FLA_NPU_OPP_PATH FLA_NPU_EXPERIMENTAL_OPP_PATH FLA_NPU_STABLE_LIB\n'
        +'export FLA_NPU_DISABLE_PTH=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_CUSTOM_OPP_PATH='+shlex.quote(str(vendor))+'\n'
        +shlex.join(command)+'\ncode=$?\nprintf \'%s\\n\' "$code" > '+shlex.quote(str(status))+'\nexit "$code"\n')
    (a.output/'launch.json').write_text(json.dumps(dict(command=command,physical_chip=a.physical_chip,performance_accepted=False),indent=2))
    try:collect(['bash',str(wrapper)],a.output/'profile',a.physical_chip,0,timeout=900,profiler_options=['--task-time=l0','--ai-core=off'])
    finally:
        if not status.exists() or status.read_text().strip()!='0':
            (a.output/'invalid-batch.json').write_text(json.dumps(dict(reason='application missing/nonzero exit',application_status=status.read_text().strip() if status.exists() else None,accepted=False)))
    assert status.read_text().strip()=='0','application failed; msprof return code alone is insufficient'
    matrix=json.loads(a.matrix.read_text())
    assert all((a.output/'cases'/c['id']/'result.json').is_file() for c in matrix)
    print('A2_FUNCTIONAL_APPLICATION_COMPLETE',len(matrix),flush=True)
if __name__=='__main__':main()
