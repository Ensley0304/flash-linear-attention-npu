#!/usr/bin/env python3
"""Reproduce the positive-T stage table from immutable public-call evidence."""
import argparse,csv,hashlib,json
from collections import Counter
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    sources=[('aligned-regression-public-v7g/analysis-completed-prefix-v4/summary.json','aligned-regression-public-v7g/cases'),
        ('aligned-remaining-public-v7g/analysis-ordered/summary.json','aligned-remaining-public-v7g/cases'),
        ('tail-boundaries-public-v7g/analysis-ordered/summary.json','tail-boundaries-public-v7g/cases'),
        ('short-and-max-ceil-public-v7g/analysis-ordered/summary.json','short-and-max-ceil-public-v7g/cases'),
        ('fallback-guards-public-v7g/summary.json','fallback-guards-public-v7g')]
    rows=[];inputs={};files=[];precision=[];families=Counter();guarded_raw=0
    for summary,case_root in sources:
        path=a.root/summary;data=json.loads(path.read_text());cases=data.get('cases',data.get('completed'));assert cases
        assert not data.get('rejected');guarded_raw+=sum(c['raw_task_count'] for c in cases)
        for c in cases:
            assert c['guard_pass'] and c['precision_pass'] and c['output_nonfinite']==0 and c['all_raw_tasks_accounted']
            cfg=c['config'];assert 1<=cfg['tokens']<=131072
            result_path=a.root/case_root/c['case']/'accuracy/result.json';r=json.loads(result_path.read_text())
            profile=(a.root/case_root).parent/'profile' if case_root.endswith('/cases') else a.root/case_root/c['case']/'profile'
            raw_paths=list(profile.rglob('op_summary_*.csv'));assert len(raw_paths)==1
            with raw_paths[0].open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
            assert {int(v['Device_id']) for v in raw}=={c['physical_chip']},'raw profiler physical device differs from guarded chip'
            assert r['fresh_original_FP64'] and r['precision_pass'] and r['C64_original_mixed']['result'] and r['roundtrip_storage_verified']
            assert r['input_sha256']==r['actual_NPU_input_sha256'] and r['repeat_uint8_equal'] and r['initial_not_mutated']
            assert r['output_nonfinite']==0 and all(x['mixed']['result'] for x in r['heads']+r['seq_first_last_tail_windows'])
            bank=Path(r['raw_input_bank']);inputs[str(bank)]=r['raw_input_bank_sha256']
            tensor=result_path.parent/'actual-and-original-golden.pt';assert digest(tensor)==r['actual_golden_file_sha256']
            files.append(dict(case=c['case'],result=str(result_path),result_sha256=digest(result_path),actual_and_original_FP64_golden=str(tensor),sha256=r['actual_golden_file_sha256'],storage_sha256=r['tensor_storage_sha256']))
            if cfg.get('final'):assert r['C64_final_state_uint8_equal'] and r['final_nonfinite']==0
            if cfg.get('poison'):assert r['public_poison_test'] and len(r['public_poison_canary'])==2
            workspace=[v['workspace_bytes'] for v in r['public_poison_canary']]
            if workspace:assert len(set(workspace))==1
            family=c['DUT_task_pattern'][0][0] if c['actual_fast'] else 'complete C64 fallback'
            families[family]+=1
            rows.append(dict(case=c['case'],heads=cfg['heads'],tokens=cfg['tokens'],cu=cfg.get('cu'),physical_chip=c['physical_chip'],
                actual_native=c['actual_fast'],actual_family=family,complete_DUT_tasks=c['actual_DUT_tasks'],
                C32_us=c['C32_us'],C64_complete_us=c['C64_complete_us'],min_adjacent_ratio=c['min_ratio'],
                group_medians_us=[g['kernel_median_us'] for g in c['groups']],ratios=c['ratios'],
                C32_first_group_wall_us=c['groups'][1]['wall_median_us'] if c['groups'] else None,
                C64_first_group_wall_us=c['groups'][0]['wall_median_us'] if c['groups'] else None,
                public_workspace_bytes=workspace[0] if workspace else None,public_memory=c['public_memory'],
                original_eight_uint8_control=c['original_eight_control_uint8_equal'],head_passes=c['head_passes'],window_passes=c['seq_first_last_tail_passes'],
                raw_tasks=c['raw_task_count'],auxiliary_FP32_final_strict=c['auxiliary_FP32_final_strict']))
            precision.append(r)
    assert len(rows)==100 and len({r['case'] for r in rows})==100
    for path,sha in inputs.items():assert digest(Path(path))==sha
    old=[r for r in rows if r['original_eight_uint8_control']];assert len(old)==8 and all(r['min_adjacent_ratio']>=1.8 for r in old)
    report=dict(scope='developer positive-T phase; normal Python/Stable/ACLNN; not independent coordinator acceptance',range=[1,131072],
        cases=rows,precision_whole_passes=len(rows),precision_head_passes=sum(r['head_passes'] for r in rows),
        precision_seq_first_last_tail_window_passes=sum(r['window_passes'] for r in rows),output_nonfinite=0,
        native_cases=sum(r['actual_native'] for r in rows),fallback_cases=sum(not r['actual_native'] for r in rows),families=dict(families),
        original_eight_min_ratio=min(r['min_adjacent_ratio'] for r in old),all_raw_tasks=guarded_raw,
        sources=sources,actual_tensor_files=files,input_banks=[dict(path=p,sha256=s) for p,s in inputs.items()],
        all_actual_and_original_golden_files_read_back_SHA=True,all_input_banks_read_back_SHA=True,
        ATK=False,MSS=False,auxiliary_FP32_final_strict_is_separate=True,
        timing='C64 ordered P/H/F summed per call then median; warm2 repeat5, six alternating groups; all five adjacent C64/C32 ratios retained; all raw rows retained',
        task_attribution='serial synchronized complete calls and exact ordered task patterns; device/host timestamp differences retained; no timestamp widening')
    (a.output/'stage.json').write_text(json.dumps(report,indent=2)+'\n')
    scalar=['case','heads','tokens','cu','physical_chip','actual_native','actual_family','complete_DUT_tasks','C32_us','C64_complete_us','min_adjacent_ratio','C32_first_group_wall_us','C64_first_group_wall_us','public_workspace_bytes','original_eight_uint8_control','head_passes','window_passes','raw_tasks']
    with (a.output/'performance.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=scalar);w.writeheader();w.writerows({k:r[k] for k in scalar} for r in rows)
    print(json.dumps({k:report[k] for k in ('precision_whole_passes','precision_head_passes','precision_seq_first_last_tail_window_passes','native_cases','fallback_cases','all_raw_tasks','original_eight_min_ratio')}),flush=True)

if __name__=='__main__':main()
