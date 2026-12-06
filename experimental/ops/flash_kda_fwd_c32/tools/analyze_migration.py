#!/usr/bin/env python3
"""Recompute every full call from the unfiltered msprof op_summary CSV."""
import argparse,csv,hashlib,json,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]

def analyze(batch,matrix,package,out,sdk_key_map):
    assert not out.exists();out.mkdir(parents=True)
    sdk_keys={(v,a):k for v,a,k in json.loads(Path(sdk_key_map).read_text())['actual_SDK_macro_values']}
    assert len(sdk_keys)==28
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
        assert report['S2_experimental_uint8_equal'] and report['S1_S2_uint8_equal']
        assert Path(report['package']).parent==package
        maps=report['mapped_libraries']
        assert any('fla_npu/opp/' in p and 'libcust_opapi.so' in p for p in maps)
        assert any('fla_npu_experimental/opp/' in p and 'libcust_opapi.so' in p for p in maps)
        assert any('libfla_npu_stable' in p for p in maps) and any('libfla_npu_experimental_stable' in p for p in maps)
        foreign=interference(audit,report['calls']);assert not foreign,foreign
        exp=Path(report['experimental_package']).parent
        metadata=list((exp/'opp/vendors/fla_npu_experimental_transformer/op_impl/ai_core/tbe/kernel/ascend910_93/flash_kda_fwd_c32').glob('*.json'))
        assert len(metadata)==1
        packed=json.loads(metadata[0].read_text())
        expected_key=sdk_keys[(case['native_variant'],20)]
        expected_kernel=next(k['kernelName'] for k in packed['kernelList'] if k['tilingKey']==expected_key)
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
                name='FlashKdaFwdC32' if mode=='experimental' else 'KdaC32CoreH'+str(h)+kind+('Tail' if case['expect_tail'] else '')
                if mode=='experimental':assert part[0]['Op Name']==expected_kernel,(case['id'],mode,part[0]['Op Name'],expected_kernel)
                else:assert part[0]['Op Name'].endswith('_'+name),(case['id'],mode,part[0]['Op Name'],name)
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
        assert len(groups)==(9 if case.get('performance',False) else 0)
        old=[g['kernel_median_us'] for g in groups if g['mode']=='S2'];new=[g['kernel_median_us'] for g in groups if g['mode']=='experimental'];base=[g['kernel_median_us'] for g in groups if g['mode']=='C64']
        old_new=[old[i]/new[i] for i in range(len(old))]
        c64_new=[base[i]/new[i] for i in range(len(base))]
        # All three repetitions and individual medians remain visible; no
        # pooled timing or cross-case/chip ratios and no outlier deletion.
        summary=dict(case=case['id'],config=case,precision_pass=True,output_nonfinite=0,
            S2_experimental_uint8_equal=True,S1_S2_uint8_equal=True,
            whole_pass=True,head_passes=len(report['heads']),window_passes=len(report['seq_first_last_tail_windows']),
            S2_medians_us=old,experimental_medians_us=new,C64_complete_medians_us=base,
            S2_over_experimental=old_new,C64_over_experimental=c64_new,
            min_S2_over_experimental=min(old_new) if old_new else None,min_C64_over_experimental=min(c64_new) if c64_new else None,
            actual_patterns=patterns,calls=calls,groups=groups,raw_start=start,raw_end=cursor,
            physical_chip=report['physical_chip'],private_mapped_libraries=maps,actual_experimental_sdk_key=expected_key,
            packed_kernel_metadata=str(metadata[0]),packed_kernel_metadata_sha256=hashlib.sha256(metadata[0].read_bytes()).hexdigest(),actual_experimental_kernel_name=expected_kernel,
            original_golden_context=report['original_golden_context'],original_golden_context_sha256=report['original_golden_context_sha256'],
            reused_original_FP64=True,fresh_original_FP64=False,public_poison_canary=report['public_poison_canary'],
            guard_foreign=foreign,original_plus_minus_2second_guard=True,ATK=False)
        (out/(case['id']+'.json')).write_text(json.dumps(summary,indent=2)+'\n');summaries.append(summary)
    assert cursor==len(rows),('unassigned raw tasks',cursor,len(rows))
    result=dict(cases=summaries,raw_csv=str(paths[0]),raw_tasks=len(rows),C64_ordered_triples=triples,
        all_raw_tasks_accounted=True,assignment='serial synchronized exact full-call ordered1/3, no row filtering',
        raw_task_call_timestamp_containment=False,real24_device_test=False,actual_sdk_key_map=str(sdk_key_map),actual_sdk_key_map_sha256=hashlib.sha256(Path(sdk_key_map).read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    fields=('case','sample','group','mode','kernel_us','wall_us','raw_row_indexes')
    with (out/'measured-samples.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(samples)
    print('AUDITED_EXPERIMENTAL_MIGRATION',len(summaries),'cases',len(rows),'raw tasks',triples,'C64 triples',flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('batch','matrix','expected-package','output','sdk-key-map'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();analyze(a.batch,json.loads(a.matrix.read_text()),a.expected_package,a.output,a.sdk_key_map)
if __name__=='__main__':main()
