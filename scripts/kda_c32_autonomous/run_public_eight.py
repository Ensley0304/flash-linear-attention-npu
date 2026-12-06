#!/usr/bin/env python3
"""Finite public-route eight-model FP64/mixed and C64/C32 brackets.

The DUT uses ordinary chunk_kda_fwd throughout. Optional original private G5
controls bracket it in the same context. This is not ATK.
Each C64 observation is the ordered Prepare+H+Finalize sum of one full call.
"""
import argparse,csv,datetime,hashlib,json,os,re,shutil,statistics,subprocess,sys,time
from pathlib import Path
from selected_contract import ROOT,read_cases

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('contexts','input-receipts','python','expected-package','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--case',action='append',help='optional subset for staged verification')
    p.add_argument('--g5-baseline-build',type=Path,help='exact historical FULL controls, A/B/A and reverse in the public process')
    a=p.parse_args()
    if a.output.exists():p.error('use a fresh output directory')
    assert os.environ.get('OMP_NUM_THREADS')==os.environ.get('MKL_NUM_THREADS')=='1'
    assert a.python.is_file() and a.expected_package.is_dir()
    a.output.mkdir(parents=True);scripts=Path(__file__).parent
    for name in ('run_public_eight.py','validate_public_native.py'):
        shutil.copyfile(scripts/name,a.output/name)
    if a.g5_baseline_build:shutil.copyfile(scripts/'public_g5_control.py',a.output/'public_g5_control.py')
    # msprof realpaths Python symlinks. Bash exec preserves the actual venv prefix.
    wrapper=a.output/'public-python.sh'
    import shlex
    wrapper.write_text('#!/bin/bash\nexec '+shlex.quote(str(a.python))+' "$@"\n')
    sys.path.insert(0,str(ROOT/'tests'))
    from c32_profile_guard import collect,interference
    cases=read_cases()['cases']
    if a.case:
        assert set(a.case)<={c['id'] for c in cases}
        cases=[c for c in cases if c['id'] in a.case]
    names=['KdaC32H4DenseShort','KdaC32H4CuShort','KdaC32H4DenseLong','KdaC32H4CuLong',
           'KdaC32H8Dense','KdaC32H8CuShort','KdaC32H8Dense','KdaC32H8CuLong']
    route_names=dict(zip([c['id'] for c in read_cases()['cases']],names))
    stage='starting';completed=[];observations=[]
    identity={k:subprocess.check_output([k],text=True).strip() for k in ('hostname','whoami','pwd')}
    def write(path,data):path.write_text(json.dumps(data,indent=2)+'\n')
    def status():
        write(a.output/'status.json',dict(stage=stage,PID=os.getpid(),
            starttick=Path('/proc/self/stat').read_text().split(') ')[1].split()[19],identity=identity,completed=completed))
    def choose():
        begin=time.monotonic()
        while True:
            text=subprocess.check_output(['npu-smi','info'],text=True)
            assert {int(x) for x in re.findall(r'^\|\s+(\d+)\s+Ascend910\s',text,re.M)}==set(range(8))
            occupied={2*int(c)+int(k) for c,k,pid in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',text,re.M)}
            observations.append(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),occupied=sorted(occupied)))
            write(a.output/'availability.json',dict(scope='read-only observation, not reservation; avoids0/13',observations=observations))
            selector=next((x for x in (2,4,6,8,10,12,14,1,3,5,7,9,11,15) if x not in occupied),None)
            if selector is not None:return selector
            if time.monotonic()-begin>600:raise RuntimeError('bounded idle wait expired; no NPU context opened')
            time.sleep(5)
    try:
        for case in cases:
            cid=case['id'];out=a.output/cid;out.mkdir()
            assert shutil.disk_usage(a.output).free>=16*1024**3,'less than16GiB free; no next NPU run'
            stage=cid+':public_capture_and_brackets';status();selector=choose()
            context=a.contexts/cid/'context.pt';assert context.is_file()
            command=['bash',str(wrapper),str(scripts/'validate_public_native.py'),'--context',str(context),
                '--output',str(out/'accuracy'),'--expected-package',str(a.expected_package),
                '--expect-direct-uint8','--reference-inputs','--paired-brackets']
            if a.g5_baseline_build:command+=['--g5-baseline-build',str(a.g5_baseline_build)]
            os.environ['ASCEND_RT_VISIBLE_DEVICES']=str(selector);os.environ['KDA_A3_C32_NATIVE']='1'
            write(out/'launch.json',dict(command=command,selector=selector))
            print('PUBLIC_START',cid,'selector',selector,flush=True)
            audit=collect(command,out/'profile',selector//2,selector%2,profiler_options=['--task-time=l0','--ai-core=off'])
            r=json.loads((out/'accuracy/result.json').read_text())
            windows=r['correctness_windows']+r['G5_correctness_windows']+r['timing_probe_data']['measurement_windows']
            foreign=interference(audit,windows)
            write(out/'guard.json',dict(windows=windows,foreign=foreign,no_foreign_in_original_padded_windows=not foreign))
            assert not foreign
            assert r['precision_pass'] and r['direct_uint8_equal'] and r['roundtrip_storage_verified']
            original=json.loads((a.input_receipts/cid/'independent-original-CPU.json').read_text())
            assert r['input_sha256']==original['input_sha256']
            assert Path(r['package']).parent==a.expected_package
            private_maps={path:hash for path,hash in r['mapped_libraries'].items() if str(a.expected_package) in path}
            assert any('libcust_opapi.so' in path for path in private_maps)
            assert any('libfla_npu_stable' in path for path in private_maps)
            csvs=list((out/'profile').rglob('op_summary_*.csv'));assert len(csvs)==1
            with csvs[0].open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
            native='aclnnChunkKdaFwdV2_TryKdaChunkForwardNative_'+route_names[cid]
            def candidate(row):
                assert row['Op Name']==native
                assert (row['Block Num'],row['Mix Block Num'])==('20','40')
            for row in rows[:2]:candidate(row)
            assert len(rows)==(108 if a.g5_baseline_build else 86),('unexpected work in complete calls',len(rows))
            assert len({row['Device_id'] for row in rows})==1
            cursor=2;groups=[];stages=('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize')
            baseline_groups={}
            if a.g5_baseline_build:
                identity=r['G5_identity'];assert r['G5_original_mixed']['result']
                def baseline_row(row):
                    assert row['Op Name']==identity['entry']
                    assert (row['Block Num'],row['Mix Block Num'])==(str(identity['blocks']),str(identity['mix_blocks']))
                baseline_row(rows[cursor]);cursor+=1
                def baseline_group(label):
                    nonlocal cursor
                    part=rows[cursor:cursor+7];assert len(part)==7;cursor+=7
                    for row in part:baseline_row(row)
                    samples=[float(row['Task Duration(us)']) for row in part[2:]];assert all(x>0 for x in samples)
                    baseline_groups[label]=dict(samples_us=samples,median_us=statistics.median(samples),
                        host_wall_us=next(x['wall_us'] for x in r['timing_probe_data']['g5_groups'] if x['label']==label))
                baseline_group('before')
            for i,chunk in enumerate((64,32,64,32,64,32)):
                if a.g5_baseline_build and i==3:baseline_group('after')
                if a.g5_baseline_build and i==4:baseline_group('middle')
                samples=[];stage_samples={s:[] for s in stages}
                for call in range(7):
                    count=1 if chunk==32 else 3;part=rows[cursor:cursor+count];cursor+=count
                    if chunk==32:candidate(part[0])
                    else:
                        for s,row in zip(stages,part):
                            assert row['Op Name'].endswith('_'+s+'_'+s)
                            if call>=2:stage_samples[s].append(float(row['Task Duration(us)']))
                    if call>=2:samples.append(sum(float(row['Task Duration(us)']) for row in part))
                assert all(x>0 for x in samples)
                groups.append(dict(index=i,chunk=chunk,samples_us=samples,median_us=statistics.median(samples),
                    stage_medians_us={s:statistics.median(v) for s,v in stage_samples.items()} if chunk==64 else None,
                    host_wall_us=r['timing_probe_data']['groups'][i]['wall_us']))
            assert cursor==len(rows)
            ratios=[groups[0]['median_us']/groups[1]['median_us'],groups[2]['median_us']/groups[1]['median_us'],
                    groups[4]['median_us']/groups[3]['median_us'],groups[4]['median_us']/groups[5]['median_us']]
            row=dict(case=cid,route=native,physical_chip=selector,C32_us=groups[1]['median_us'],C64_complete_us=groups[0]['median_us'],
                ratios=ratios,min_ratio=min(ratios),groups=groups,raw_task_count=len(rows),
                whole_pass=True,head_passes=len(r['heads']),boundary_passes=len(r['boundary_windows']),output_nonfinite=0,
                all_eight_input_storages_equal_accepted_baseline=True,seven_actual_device_inputs_copyback_equal=True,
                direct_uint8_equal=True,private_mapped_libraries=private_maps,guard_pass=True,
                source_sha256=sha(scripts/'validate_public_native.py'),original_G5_bracket=bool(a.g5_baseline_build),ATK=False,
                public_memory=r['public_memory'],first_second_public_wall_us=r['wall_us'])
            if a.g5_baseline_build:
                row.update(G5_identity=r['G5_identity'],G5_groups=baseline_groups,G5_original_mixed=r['G5_original_mixed'],
                    G5_over_C32=[baseline_groups['before']['median_us']/groups[1]['median_us'],
                        baseline_groups['after']['median_us']/groups[1]['median_us'],
                        baseline_groups['middle']['median_us']/groups[3]['median_us'],
                        baseline_groups['middle']['median_us']/groups[5]['median_us']])
            write(out/'public-summary.json',row);completed.append(row);status()
            print('PUBLIC_COMPLETE',json.dumps({k:row[k] for k in ('case','C32_us','C64_complete_us','min_ratio','head_passes','boundary_passes')}),flush=True)
        stage='complete';status()
        write(a.output/'eight-summary.json',dict(scope='public Python/Stable/ACLNN, original FP64/mixed and C64/C32/C64 then C32/C64/C32; optional exact G5 A/B/A and reverse, not ATK',
            rows=completed,all_eight=len(completed)==8,all_original_attention_pass=True,
            all_at_least_1p8=all(r['min_ratio']>=1.8 for r in completed),goal_complete=False))
    except Exception as error:
        stage='failed:'+stage;status();write(a.output/'failure.json',dict(error=repr(error)));raise

if __name__=='__main__':main()
