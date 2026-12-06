#!/usr/bin/env python3
"""Audit an empty-request batch globally, retaining every state-copy task.

The single labelled positive anchor is the only attention math task. Optional
empty-state operations are accounted for as a complete batch, without claiming
per-call kernel attribution across device/host clock differences. A separate
attention-only batch must contain exactly the anchor and zero empty-call tasks.
"""
import argparse,csv,hashlib,json,sys
from pathlib import Path
from selected_contract import ROOT

def process(batch,out):
    assert not out.exists();out.mkdir(parents=True)
    (out/'analyzer.py').write_bytes(Path(__file__).read_bytes())
    r=json.loads((batch/'accuracy/result.json').read_text())
    assert r['roundtrip_exact_state_and_empty_verified'] and len(r['cases']) in (12,24)
    actual=batch/'accuracy/actual-empty-and-state.pt'
    assert hashlib.sha256(actual.read_bytes()).hexdigest()==r['actual_states_file_sha256']
    audit=json.loads((batch/'profile/processes.json').read_text())
    sys.path.insert(0,str(ROOT/'tests'));from c32_profile_guard import interference
    foreign=interference(audit,r['calls']);assert not foreign
    paths=list((batch/'profile').rglob('op_summary_*.csv'));assert len(paths)==1
    with paths[0].open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)>=1 and 'TryKdaChunkForwardNative_KdaC32H4DenseShort' in rows[0]['Op Name']
    assert sum(not c['empty'] for c in r['calls'])==1 and not r['calls'][0]['empty']
    allowed=('ZerosLikeAiCore_ZerosLike','ViewCopyAiCore_ViewCopy','TensorMoveAiCore_TensorMove')
    assert all(any(row['Op Name'].endswith('_'+s) for s in allowed) for row in rows[1:])
    attention_only=all(not c['final'] for c in r['calls'])
    if attention_only:assert len(rows)==1,'empty attention-only requests must enqueue no task'
    counts={name:sum(row['Op Name'].endswith('_'+name) for row in rows[1:]) for name in allowed}
    summary=dict(scope=__doc__,zero_cases=len(r['cases']),zero_public_calls=len(r['calls'])-1,anchor_calls=1,
        raw_csv=str(paths[0]),raw_task_count=len(rows),all_raw_tasks_accounted=True,anchor_raw_row=0,
        optional_state_raw_rows=list(range(1,len(rows))),optional_state_task_counts=counts,
        optional_state_batch_kernel_us=sum(float(row['Task Duration(us)']) for row in rows[1:]),
        all_exact_empty_and_state_checks=True,no_P_H_O_for_T0=True,
        attention_only_T0_no_task_verified=attention_only,guard_pass=True,foreign=foreign,
        raw_task_call_timestamp_containment=False,per_call_state_kernel_attribution=False,
        complete_public_wall_calls=r['calls'],ATK=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('ZERO_PUBLIC_COMPLETE',len(r['cases']),'cases',len(rows),'all raw tasks; attention-only',attention_only,flush=True)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();process(a.batch,a.output)

if __name__=='__main__':main()
