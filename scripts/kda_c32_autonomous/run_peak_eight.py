#!/usr/bin/env python3
"""Finite fresh eight capture/CPU/guarded-task self-verification, no install or routing."""
import argparse,datetime,hashlib,json,os,re,shutil,subprocess,sys,time
from pathlib import Path
from selected_contract import ROOT,read_cases

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('selection','baseline-build','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--original-input-receipts',type=Path)
    a=p.parse_args()
    if a.output.exists():p.error('use a fresh run directory')
    a.output.mkdir(parents=True);base=Path(__file__).parent
    index=json.loads(a.selection.read_text());selected={case:c for c in index['configs'] for case in c['cases']}
    assert len(selected)==8 and index['all_seven_baseline_rebuilds_byte_equal']
    cases=read_cases()['cases'];assert len(cases)==8 and set(selected)=={c['id'] for c in cases}
    assert os.environ.get('OMP_NUM_THREADS')=='1' and os.environ.get('MKL_NUM_THREADS')=='1'
    identity={k:subprocess.check_output([k],text=True).strip() for k in ('hostname','whoami','pwd')}
    completed=[];observations=[];stage='starting';self_pid=os.getpid()
    def write(name,value):
        (a.output/name).write_text(json.dumps(value,indent=2)+'\n')
    def status():
        write('status.json',dict(stage=stage,PID=self_pid,starttick=Path('/proc/self/stat').read_text().split(') ')[1].split()[19],identity=identity,completed=completed))
    for name in ('validate_peak_state_map.py','verify_peak_precision.py','profile_peak_state_map.py','summarize_msprof.py','run_peak_eight.py'):
        dest=a.output/'run-sources'/name;dest.parent.mkdir(exist_ok=True);shutil.copyfile(base/name,dest)
    def choose():
        begin=time.monotonic()
        while True:
            text=subprocess.check_output(['npu-smi','info'],text=True)
            assert {int(x) for x in re.findall(r'^\|\s+(\d+)\s+Ascend910\s',text,re.M)}==set(range(8))
            occupied={2*int(c)+int(k) for c,k,pid in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',text,re.M)}
            observations.append(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),occupied=sorted(occupied)))
            write('availability.json',dict(scope='read-only observation, not reservation; avoids0/13',observations=observations))
            candidate=next((x for x in (2,4,6,8,10,12,14,1,3,5,7,9,11,15) if x not in occupied),None)
            if candidate is not None:return candidate
            if time.monotonic()-begin>600:raise RuntimeError('bounded idle wait; no context opened')
            time.sleep(5)
    def occupants(selector):
        r=subprocess.check_output(['npu-smi','info','-t','proc-mem','-i',str(selector//2),'-c',str(selector%2)],text=True)
        return [int(x) for x in re.findall(r'Process id:\s*(\d+)',r)]
    def ancestry(pid):
        seen=set()
        while pid>1 and pid not in seen:
            seen.add(pid)
            try:pid=int(Path('/proc/'+str(pid)+'/stat').read_text().split(') ')[1].split()[1])
            except (FileNotFoundError,ValueError):break
        return seen
    def run(command,log,env,guard_selector=None):
        audit=[];begin=time.monotonic()
        with log.open('w') as f:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                if guard_selector is not None:
                    audit += [dict(pid=pid,own=proc.pid in ancestry(pid),observed_monotonic=time.monotonic()) for pid in occupants(guard_selector)]
                if time.monotonic()-begin>1800:proc.terminate();proc.wait();raise TimeoutError('own task subprocess exceeded finite timeout')
                time.sleep(.5)
        if guard_selector is not None:
            until=time.monotonic()+2.1
            while time.monotonic()<until:
                audit += [dict(pid=pid,own=pid==proc.pid,observed_monotonic=time.monotonic()) for pid in occupants(guard_selector)]
                time.sleep(.5)
        if proc.returncode:raise RuntimeError(str(log)+' exit='+str(proc.returncode))
        return audit
    try:
        for case in cases:
            cid=case['id'];c=selected[cid];out=a.output/cid;out.mkdir();build=Path(c['receipt']).parent
            if shutil.disk_usage(a.output).free<16*1024**3:raise RuntimeError('less than16GiB free; preserve evidence and do not start next case')
            stage=cid+':actual_capture';status();selector=choose()
            env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=str(selector));context=out/'context.pt'
            command=[sys.executable,str(base/'validate_peak_state_map.py'),'--build',str(build),'--baseline-build',str(a.baseline_build),
                '--case',cid,'--card',str(selector//2),'--chip',str(selector%2),'--host-poison','--skip-fp64','--repeat','1',
                '--wait-idle-seconds','600','--clean-idle-seconds','3','--dump-context',str(context),'--output',str(out/'capture')]
            if c['changed']:command+=['--reference-map-build',str(Path(c['baseline_receipt']).parent)]
            print('CAPTURE',cid,'selector',selector,flush=True)
            audit=run(command,out/'capture.log',env,selector);r=json.loads((out/'capture/result.json').read_text())
            assert r['precision_pass'] is None and r['finite'] and r['poison_equal'] and r['loaded']['sha256']==c['object_sha256']
            windows=r['correctness_windows'];foreign=[x for x in audit if not x['own'] and any(w['begin_monotonic']-2<=x['observed_monotonic']<=w['end_monotonic']+2 for w in windows)]
            (out/'capture-guard.json').write_text(json.dumps(dict(command=command,windows=windows,policy='two-second padding; PID ancestry, no foreign commands inspected',audit=audit,foreign=foreign),indent=2)+'\n');assert not foreign
            stage=cid+':original_CPU';status()
            run([sys.executable,str(base/'verify_peak_precision.py'),'--context',str(context),'--output',str(out/'cpu')],out/'cpu.log',dict(os.environ))
            cpu=json.loads((out/'cpu/original-CPU.json').read_text());assert cpu['passed'] and cpu['roundtrip_storage_verified']
            if a.original_input_receipts:
                original=json.loads((a.original_input_receipts/cid/'independent-original-CPU.json').read_text())
                assert cpu['input_sha256']==original['input_sha256'];cpu['all_eight_input_storages_equal_accepted_baseline']=True
                (out/'cpu/original-CPU.json').write_text(json.dumps(cpu,indent=2)+'\n')
            stats=[]
            for suffix,extra in (('task',[]),('task-reverse',['--reverse-bracket'])):
                stage=cid+':'+suffix;status();selector=choose();env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=str(selector))
                command=[sys.executable,str(base/'profile_peak_state_map.py'),'--build',str(build),'--baseline-build',str(a.baseline_build),
                    '--case',cid,'--card',str(selector//2),'--chip',str(selector%2),'--host-poison','--output',str(out/suffix),'--profile-dir',str(out/('profile-'+suffix)),*extra]
                if c['changed']:command+=['--reference-map-build',str(Path(c['baseline_receipt']).parent)]
                print('PROFILE',cid,suffix,'selector',selector,flush=True);run(command,out/(suffix+'.log'),env)
                guard=json.loads((out/suffix/'measurement-guard.json').read_text());assert guard['no_foreign_observed_in_padded_windows']
                result=json.loads((out/suffix/'result.json').read_text());assert result['loaded']['sha256']==c['object_sha256']
                stats.append(json.loads((out/suffix/'task-summary.json').read_text()))
            ratios=[stats[0]['C64_over_C32'],stats[1]['C64_over_C32'],stats[1]['C64_over_C32_after']]
            row=dict(case=cid,config=c['id'],object_sha256=c['object_sha256'],changed=c['changed'],original_attention_pass=True,
                head_passes=len(cpu['heads']),boundary_passes=len(cpu['boundary_windows']),nonfinite_output=cpu['output_nonfinite'],nonfinite_state=cpu['state_nonfinite'],
                auxiliary_FP32_state_strict_pass=cpu['auxiliary_FP32_state_strict']['result'],ratios=ratios,min_ratio=min(ratios),all_at_least_1p8=min(ratios)>=1.8,
                C32_forward_us=stats[0]['C32']['median_us'],C64_complete_forward_us=stats[0]['C64_complete']['median_us'])
            if c['changed']:row['same_session_baseline_over_candidate']=[stats[0]['before_over_candidate'],stats[0]['after_over_candidate'],stats[1]['middle_over_candidate_before'],stats[1]['middle_over_candidate_after']]
            else:row['baseline_relation']='same exact compiled object as accepted cd71; fresh timing brackets are historical G5, not a separate cd71 call'
            completed.append(row);status();print('CASE_COMPLETE',json.dumps(row),flush=True)
        stage='complete_measurements';status();write('eight-summary.json',dict(scope='private direct developer self-verification, not public ACLNN/ATK or independent review',
            baseline_commit=index['baseline_commit'],rows=completed,all_original_attention_pass=True,all_at_least_1p8=all(x['all_at_least_1p8'] for x in completed),goal_complete=False))
    except Exception as error:
        stage='failed:'+stage;status();write('failure.json',dict(error=repr(error)));raise

if __name__=='__main__':main()
