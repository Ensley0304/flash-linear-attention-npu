#!/usr/bin/env python3
"""Account for every A2 functional raw task; this is not a performance benchmark."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'tests'))
from c32_profile_guard import interference

def main():
    p=argparse.ArgumentParser()
    for k in ('batch','matrix','sdk-key-map','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(exist_ok=False)
    assert (a.batch/'application-exit-code.txt').read_text().strip()=='0','application failure is not a valid batch'
    matrix=json.loads(a.matrix.read_text());keys={(v,n):key for v,n,key in json.loads(a.sdk_key_map.read_text())['actual_SDK_macro_values']};assert len(keys)==28
    csvpath,=list((a.batch/'profile').rglob('op_summary_*.csv'))
    with csvpath.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert rows and all(float(x['Task Start Time(us)'])<=float(y['Task Start Time(us)']) for x,y in zip(rows,rows[1:]))
    assert len({row['Device_id'] for row in rows})==1
    audit=json.loads((a.batch/'profile/processes.json').read_text());cursor=0;summaries=[]
    for case in matrix:
        d=json.loads((a.batch/'cases'/case['id']/'result.json').read_text());assert d['functional_pass'] and d['output_nonfinite']==0 and d['input_and_metadata_unchanged']
        assert not interference(audit,d['calls'])
        package=Path(d['experimental_package']).parent
        metadata,=list((package/'opp/vendors/fla_npu_experimental_transformer/op_impl/ai_core/tbe/kernel/ascend910b/flash_kda_fwd_c32').glob('*.json'))
        entries=json.loads(metadata.read_text())['kernelList'];key=keys[case['native_variant'],20]
        expected=next(x['kernelName'] for x in entries if x['tilingKey']==key);calls=[]
        for call in d['calls']:
            row=rows[cursor];assert row['Op Name']==expected,(case['id'],cursor,row['Op Name'],expected)
            assert (row['Block Num'],row['Mix Block Num'])==('20','40')
            calls.append(dict(call,raw_row_index=cursor,actual_kernel=row['Op Name'],diagnostic_task_us=float(row['Task Duration(us)'])))
            cursor+=1
        summary=dict(case=case,actual_SDK_key=key,actual_kernel=expected,metadata=str(metadata),metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),calls=calls,poison=len(d['public_poison_canary']),ACLNN_negative=len(d['ACLNN_negative_descriptors']),Python_negative=len(d['Python_negative_requests']),original_plus_minus_2second_guard=True,performance_accepted=False,precision_pending_original_CPU_review=True)
        summaries.append(summary)
        (a.output/(case['id']+'.json')).write_text(json.dumps(summary,indent=2))
    assert cursor==len(rows),('unaccounted raw tasks',cursor,len(rows))
    report=dict(cases=summaries,raw_csv=str(csvpath),raw_csv_sha256=hashlib.sha256(csvpath.read_bytes()).hexdigest(),raw_tasks=len(rows),complete_calls=cursor,all_raw_accounted=True,all_full_single_MIX=True,assignment='one task per synchronized complete call, no filtering',timestamp_containment=False,performance_accepted=False,precision_pending_original_CPU_review=True)
    (a.output/'summary.json').write_text(json.dumps(report,indent=2));print('A2_ALL_FUNCTIONAL_RAW_ACCOUNTED',len(matrix),len(rows),flush=True)
if __name__=='__main__':main()
