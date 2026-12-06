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
    for name in ('run_public_dynamic.py','validate_public_dynamic.py'):
        if not (a.output/name).exists():shutil.copyfile(scripts/name,a.output/name)
    wrapper=a.output/'public-python.sh';wrapper.write_text('#!/bin/bash\nexec '+shlex.quote(str(a.python))+' "$@"\n')
    sys.path.insert(0,str(ROOT/'tests'));from c32_profile_guard import collect,interference
    matrix=json.loads(a.matrix.read_text());assert len({c['id'] for c in matrix})==len(matrix)
    observations=[];completed=[];stage='starting'
    identity={k:subprocess.check_output([k],text=True).strip() for k in ('hostname','whoami','pwd')}
    def status():write(a.output/'status.json',dict(stage=stage,PID=os.getpid(),starttick=Path('/proc/self/stat').read_text().split(') ')[1].split()[19],identity=identity,completed=[c['case'] for c in completed]))
    def choose():
        begin=time.monotonic()
        while True:
            text=subprocess.check_output(['npu-smi','info'],text=True)
            assert {int(x) for x in re.findall(r'^\|\s+(\d+)\s+Ascend910\s',text,re.M)}==set(range(8))
            occupied={2*int(c)+int(k) for c,k,pid in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',text,re.M)}
            observations.append(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),occupied=sorted(occupied)))
            write(a.output/'availability.json',dict(scope='read-only observation; no reservation; excludes0/13',observations=observations))
            choice=next((v for v in (2,4,6,8,10,12,14,1,3,5,7,9,11,15) if v not in occupied),None)
            if choice is not None:return choice
            if time.monotonic()-begin>600:raise RuntimeError('bounded idle wait expired')
            time.sleep(5)
    try:
        for case in matrix:
            stage=case['id'];status();out=a.output/stage;out.mkdir(exist_ok=a.reuse_collected)
            if (out/'case.json').exists():assert json.loads((out/'case.json').read_text())==case
            else:write(out/'case.json',case)
            f=os.statvfs(out);assert (f.f_bfree if os.geteuid()==0 else f.f_bavail)*f.f_frsize>=16*1024**3
            reuse=a.reuse_collected and (out/'accuracy/result.json').is_file() and (out/'profile/processes.json').is_file()
            selector=json.loads((out/'launch.json').read_text())['selector'] if reuse else choose()
            os.environ['ASCEND_RT_VISIBLE_DEVICES']=str(selector);os.environ['KDA_A3_C32_NATIVE']='1'
            command=['bash',str(wrapper),str(scripts/'validate_public_dynamic.py'),'--case-json',str(out/'case.json'),'--expected-package',str(a.expected_package),'--output',str(out/'accuracy'),'--input-bank',str(a.input_bank)]
            if reuse:
                audit=json.loads((out/'profile/processes.json').read_text());print('DYNAMIC_REPARSE',stage,flush=True)
            else:
                write(out/'launch.json',dict(command=command,selector=selector));print('DYNAMIC_START',stage,'selector',selector,flush=True)
                audit=collect(command,out/'profile',selector//2,selector%2,timeout=2400,profiler_options=['--task-time=l0','--ai-core=off'])
            r=json.loads((out/'accuracy/result.json').read_text());foreign=interference(audit,r['calls'])
            write(out/'guard.json',dict(windows=r['calls'],foreign=foreign,original_plus_minus_2seconds=True,pass_guard=not foreign));assert not foreign
            assert r['precision_pass'] and r['roundtrip_storage_verified'] and Path(r['package']).parent==a.expected_package
            maps={k:v for k,v in r['mapped_libraries'].items() if str(a.expected_package) in k}
            assert any('libcust_opapi.so' in k for k in maps) and any('libfla_npu_stable' in k for k in maps)
            csvs=list((out/'profile').rglob('op_summary_*.csv'));assert len(csvs)==1
            with csvs[0].open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
            assert rows and len({x['Device_id'] for x in rows})==1
            # No task filtering: every raw row is assigned to a complete public
            # call, including cold calls, warmups and optional state adapters.
            c64_names=('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize')
            def is64(part):return len(part)==3 and all(row['Op Name'].endswith('_'+s+'_'+s) for row,s in zip(part,c64_names))
            c64_count=sum(c['requested_chunk']==64 for c in r['calls']);dut_count=len(r['calls'])-c64_count
            rest=len(rows)-3*c64_count;assert rest>0 and rest%dut_count==0,(len(rows),len(r['calls']))
            dut_tasks=rest//dut_count;cursor=0;call_rows=[];dut_pattern=None
            for call in r['calls']:
                n=3 if call['requested_chunk']==64 else dut_tasks;part=rows[cursor:cursor+n];cursor+=n;assert len(part)==n
                if call['requested_chunk']==64:assert is64(part)
                else:
                    pattern=[(x['Op Name'],x['OP Type'],x['Block Num'],x['Mix Block Num']) for x in part]
                    if dut_pattern is None:dut_pattern=pattern
                    else:assert pattern==dut_pattern
                values=[float(x['Task Duration(us)']) for x in part];assert all(v>0 for v in values)
                call_rows.append(dict(**call,raw_start=cursor-n,raw_end=cursor,task_count=n,kernel_us=sum(values),task_us=values))
            assert cursor==len(rows)
            fast=dut_tasks==1 and 'TryKdaChunkForwardNative_KdaC32' in rows[0]['Op Name']
            if fast:assert (rows[0]['Block Num'],rows[0]['Mix Block Num'])==('20','40')
            assert fast==case['expect_fast'],('actual route mismatch',dut_pattern,case)
            if not fast:assert any('ChunkKdaFwdPrepare' in x[0] for x in dut_pattern) and any('ChunkKdaFwdFinalize' in x[0] for x in dut_pattern)
            groups=[]
            for group in r['groups']:
                i=group['index'];part=[v for v in call_rows if v['label'].startswith(f'group-{i}-sample-')];assert len(part)==5
                samples=[v['kernel_us'] for v in part]
                groups.append(dict(**group,kernel_samples_us=samples,kernel_median_us=statistics.median(samples),wall_median_us=statistics.median(group['wall_us'])))
            ratios=[]
            if groups:
                assert len(groups)==6
                med=[g['kernel_median_us'] for g in groups];ratios=[med[0]/med[1],med[2]/med[1],med[4]/med[3],med[4]/med[5]]
            summary=dict(case=case['id'],config=case,physical_chip=selector,actual_fast=fast,actual_DUT_tasks=dut_tasks,DUT_task_pattern=dut_pattern,raw_task_count=len(rows),calls=call_rows,groups=groups,ratios=ratios,min_ratio=min(ratios) if ratios else None,C32_us=groups[1]['kernel_median_us'] if groups else None,C64_complete_us=groups[0]['kernel_median_us'] if groups else None,precision_pass=True,whole_pass=True,head_passes=len(r['heads']),seq_first_last_tail_passes=len(r['seq_first_last_tail_windows']),original_eight_control_uint8_equal=r['original_eight_control_uint8_equal'],output_nonfinite=0,guard_pass=True,private_mapped_libraries=maps,public_memory=r['public_memory'],cold_wall_us=r['cold_wall_us'],auxiliary_FP32_final_strict=r['auxiliary_FP32_final_strict'],ATK=False,all_raw_tasks_accounted=True)
            write(out/'summary.json',summary);completed.append(summary);write(a.output/'summary.json',dict(scope='developer public dynamic T stage; complete raw calls, no filtering; not coordinator acceptance',completed=completed));status()
            print('DYNAMIC_COMPLETE',json.dumps({k:summary[k] for k in ('case','actual_fast','actual_DUT_tasks','raw_task_count','C32_us','C64_complete_us','min_ratio')}),flush=True)
        stage='complete';status()
    except Exception as e:
        stage='failed:'+stage;status();write(a.output/'failure.json',dict(error=repr(e)));raise

if __name__=='__main__':main()
