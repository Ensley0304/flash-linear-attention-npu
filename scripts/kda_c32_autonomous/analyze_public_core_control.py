#!/usr/bin/env python3
"""Recompute every full call from the unfiltered msprof op_summary CSV."""
import argparse,csv,json,statistics,sys
from pathlib import Path
from selected_contract import ROOT

def analyze(batch,matrix,package,out):
    assert not out.exists();out.mkdir(parents=True)
    sys.path.insert(0,str(ROOT/'tests'));from c32_profile_guard import interference
    audit=json.loads((batch/'profile/processes.json').read_text())
    paths=list((batch/'profile').rglob('op_summary_*.csv'));assert len(paths)==1
    with paths[0].open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert rows and all(float(x['Task Start Time(us)'])<=float(y['Task Start Time(us)']) for x,y in zip(rows,rows[1:]))
    assert len({r['Device_id'] for r in rows})==1
    c64=('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize')
    cursor=0;summaries=[];samples=[];triples=0
    for case in matrix:
        report=json.loads((batch/'cases'/case['id']/'result.json').read_text())
        assert report['precision_pass'] and report['roundtrip_storage_verified']
        assert report['frozen20_core20_uint8_equal'] and report['S1_frozen20_uint8_equal']
        assert Path(report['package']).parent==package
        maps={p:s for p,s in report['mapped_libraries'].items() if str(package) in p}
        assert any('libcust_opapi.so' in p for p in maps) and any('libfla_npu_stable' in p for p in maps)
        foreign=interference(audit,report['calls']);assert not foreign,foreign
        calls=[];patterns={};start=cursor
        for call in report['calls']:
            mode=call['mode'];count=3 if mode=='C64' else 1
            indexes=list(range(cursor,cursor+count));part=rows[cursor:cursor+count];cursor+=count
            assert len(part)==count
            if mode=='C64':
                assert all(row['Op Name'].endswith('_'+name+'_'+name) for row,name in zip(part,c64));triples+=1
            else:
                h,t=case['heads'],case['tokens'];cu=case.get('cu');dense=cu is None or len(cu)==2
                kind='Dense' if dense else 'Cu'
                if not (dense and h==8):kind+='Short' if t<=16384 else 'Long'
                name=('KdaC32Core' if mode=='core20' else 'KdaC32')+'H'+str(h)+kind+('Tail' if case['expect_tail'] else '')
                assert part[0]['Op Name'].endswith('_'+name),(case['id'],mode,part[0]['Op Name'],name)
                assert (part[0]['Block Num'],part[0]['Mix Block Num'])==('20','40')
                pattern=[(r['Op Name'],r['OP Type'],r['Block Num'],r['Mix Block Num']) for r in part]
                if mode in patterns:assert patterns[mode]==pattern
                else:patterns[mode]=pattern
            times=[float(r['Task Duration(us)']) for r in part];assert all(v>0 for v in times)
            calls.append(dict(call,raw_row_indexes=indexes,task_us=times,kernel_us=sum(times),
                raw_start_minus_host_begin_us=float(part[0]['Task Start Time(us)'])-call['begin_unix_ns']/1000,
                raw_end_minus_host_end_us=float(part[-1]['Task Start Time(us)'])+float(part[-1]['Task Duration(us)'])-call['end_unix_ns']/1000))
        groups=[]
        for group in report['groups']:
            index=group['index'];picked=[c for c in calls if c['label'].startswith(f'group-{index}-sample-')]
            assert len(picked)==5 and all(c['mode']==group['mode'] for c in picked)
            times=[c['kernel_us'] for c in picked]
            groups.append(dict(group,kernel_samples_us=times,kernel_median_us=statistics.median(times),wall_median_us=statistics.median(group['wall_us'])))
            samples.extend(dict(case=case['id'],group=index,mode=c['mode'],sample=i,kernel_us=c['kernel_us'],wall_us=c['wall_us'],raw_row_indexes=c['raw_row_indexes']) for i,c in enumerate(picked))
        assert len(groups)==9
        old=[g['kernel_median_us'] for g in groups if g['mode']=='frozen20'];new=[g['kernel_median_us'] for g in groups if g['mode']=='core20'];base=[g['kernel_median_us'] for g in groups if g['mode']=='C64']
        old_new=[old[i]/new[i] for i in range(3)]
        c64_new=[base[i]/new[i] for i in range(3)]
        # All three repetitions and individual medians remain visible; no
        # pooled timing or cross-case/chip ratios and no outlier deletion.
        summary=dict(case=case['id'],config=case,precision_pass=True,output_nonfinite=0,
            frozen20_core20_uint8_equal=True,S1_frozen20_uint8_equal=True,
            whole_pass=True,head_passes=len(report['heads']),window_passes=len(report['seq_first_last_tail_windows']),
            frozen20_medians_us=old,core20_medians_us=new,C64_complete_medians_us=base,
            frozen20_over_core20=old_new,C64_over_core20=c64_new,
            min_frozen20_over_core20=min(old_new),min_C64_over_core20=min(c64_new),
            actual_patterns=patterns,calls=calls,groups=groups,raw_start=start,raw_end=cursor,
            physical_chip=report['physical_chip'],private_mapped_libraries=maps,
            original_golden_context=report['original_golden_context'],original_golden_context_sha256=report['original_golden_context_sha256'],
            reused_original_FP64=True,fresh_original_FP64=False,public_poison_canary=report['public_poison_canary'],
            guard_foreign=foreign,original_plus_minus_2second_guard=True,ATK=False)
        (out/(case['id']+'.json')).write_text(json.dumps(summary,indent=2)+'\n');summaries.append(summary)
    assert cursor==len(rows),('unassigned raw tasks',cursor,len(rows))
    result=dict(cases=summaries,raw_csv=str(paths[0]),raw_tasks=len(rows),C64_ordered_triples=triples,
        all_raw_tasks_accounted=True,assignment='serial synchronized exact full-call ordered1/3, no row filtering',
        raw_task_call_timestamp_containment=False,real24_device_test=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    fields=('case','sample','group','mode','kernel_us','wall_us','raw_row_indexes')
    with (out/'measured-samples.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(samples)
    print('AUDITED_CORE_CONTROL',len(summaries),'cases',len(rows),'raw tasks',triples,'C64 triples',flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('batch','matrix','expected-package','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();analyze(a.batch,json.loads(a.matrix.read_text()),a.expected_package,a.output)
if __name__=='__main__':main()
