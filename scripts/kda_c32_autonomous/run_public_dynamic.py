#!/usr/bin/env python3
"""Bounded public dynamic-T precision and complete-call profiler collector."""
import argparse,csv,datetime,hashlib,json,os,re,shlex,shutil,statistics,subprocess,sys,time
from pathlib import Path
from selected_contract import ROOT

def write(path,data):path.write_text(json.dumps(data,indent=2)+'\n')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('matrix','python','expected-package','output','input-bank'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--reuse-collected',action='store_true',help='parse immutable successful captures after a parser-only failure; never rerun a collected case')
    a=p.parse_args();assert not a.output.exists() or a.reuse_collected;a.output.mkdir(parents=True,exist_ok=a.reuse_collected)
    assert os.environ.get('OMP_NUM_THREADS')==os.environ.get('MKL_NUM_THREADS')=='1'
    scripts=Path(__file__).parent
    for name in ('run_public_dynamic.py','validate_public_dynamic.py','public_dynamic_analysis.py','public_dynamic_assignment.py'):
        if not (a.output/name).exists():shutil.copyfile(scripts/name,a.output/name)
    wrapper=a.output/'public-python.sh';wrapper.write_text('#!/bin/bash\nexec '+shlex.quote(str(a.python))+' "$@"\n')
    sys.path.insert(0,str(ROOT/'tests'));from c32_profile_guard import collect,interference
    matrix=json.loads(a.matrix.read_text());assert len({c['id'] for c in matrix})==len(matrix)
    observations=[];completed=[];stage='starting'
    identity={k:subprocess.check_output([k],text=True).strip() for k in ('hostname','whoami','pwd')}
    def status():write(a.output/'status.json',dict(stage=stage,PID=os.getpid(),starttick=Path('/proc/self/stat').read_text().split(') ')[1].split()[19],identity=identity,completed=[c['case'] for c in completed]))
    def choose():
        begin=time.monotonic();idle_since={}
        while True:
            text=subprocess.check_output(['npu-smi','info'],text=True)
            assert {int(x) for x in re.findall(r'^\|\s+(\d+)\s+Ascend910\s',text,re.M)}==set(range(8))
            occupied={2*int(c)+int(k) for c,k,pid in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',text,re.M)}
            observations.append(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),occupied=sorted(occupied)))
            write(a.output/'availability.json',dict(scope='read-only observation; no reservation; excludes0/13',observations=observations))
            now=time.monotonic()
            for v in range(16):
                if v in occupied:idle_since.pop(v,None)
                elif v not in idle_since:idle_since[v]=now
            choice=next((v for v in (2,4,6,8,10,12,14,1,3,5,7,9,11,15) if v in idle_since and now-idle_since[v]>=5.),None)
            if choice is not None:return choice
            if time.monotonic()-begin>600:raise RuntimeError('bounded idle wait expired')
            time.sleep(.5)
    try:
        for case in matrix:
            stage=case['id'];status();out=a.output/stage;out.mkdir(exist_ok=a.reuse_collected)
            if (out/'case.json').exists():assert json.loads((out/'case.json').read_text())==case
            else:write(out/'case.json',case)
            f=os.statvfs(out);assert (f.f_bfree if os.geteuid()==0 else f.f_bavail)*f.f_frsize>=16*1024**3
            reuse=a.reuse_collected and (out/'accuracy/result.json').is_file() and (out/'profile/processes.json').is_file()
            selector=json.loads((out/'launch.json').read_text())['selector'] if reuse else choose()
            os.environ['ASCEND_RT_VISIBLE_DEVICES']=str(selector);os.environ['KDA_A3_C32_NATIVE']='0' if case.get('disable_native') else '1'
            command=['bash',str(wrapper),str(scripts/'validate_public_dynamic.py'),'--case-json',str(out/'case.json'),'--expected-package',str(a.expected_package),'--output',str(out/'accuracy'),'--input-bank',str(a.input_bank)]
            if reuse:
                audit=json.loads((out/'profile/processes.json').read_text());print('DYNAMIC_REPARSE',stage,flush=True)
            else:
                write(out/'launch.json',dict(command=command,selector=selector));print('DYNAMIC_START',stage,'selector',selector,flush=True)
                audit=collect(command,out/'profile',selector//2,selector%2,timeout=2400,profiler_options=['--task-time=l0','--ai-core=off'])
            r=json.loads((out/'accuracy/result.json').read_text());foreign=interference(audit,r['calls'])
            write(out/'guard.json',dict(windows=r['calls'],foreign=foreign,original_plus_minus_2seconds=True,pass_guard=not foreign));assert not foreign
            assert r['precision_pass'] and r['roundtrip_storage_verified'] and Path(r['package']).parent==a.expected_package
            csvs=list((out/'profile').rglob('op_summary_*.csv'));assert len(csvs)==1
            with csvs[0].open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
            from public_dynamic_analysis import analyze
            from public_dynamic_assignment import assign
            indexes,assignment=assign(r,case,rows)
            write(out/'assignment-proof.json',assignment)
            summary=analyze(r,case,selector,a.expected_package,rows,explicit_assignments=indexes)
            write(out/'summary.json',summary);completed.append(summary);write(a.output/'summary.json',dict(scope='developer public dynamic T stage; complete raw calls, no filtering; not coordinator acceptance',completed=completed));status()
            print('DYNAMIC_COMPLETE',json.dumps({k:summary[k] for k in ('case','actual_fast','actual_DUT_tasks','raw_task_count','C32_us','C64_complete_us','min_ratio')}),flush=True)
        stage='complete';status()
    except Exception as e:
        stage='failed:'+stage;status();write(a.output/'failure.json',dict(error=repr(e)));raise

if __name__=='__main__':main()
