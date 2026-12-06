"""Unique complete-call accounting for synchronized native/C64/fallback jobs.

Infer only the repeated complete DUT pattern length and optional strided-output
canary length. Every C64 control must be its exact ordered three tasks; every
other whole-call pattern must repeat exactly. Ambiguous captures are rejected.
No raw timestamps or rows are changed or discarded.
"""
def assign(report,case,rows):
    calls=report['calls'];total=len(rows)
    c64=('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize')
    pattern=lambda part:[(r['Op Name'],r['OP Type'],r['Block Num'],r['Mix Block Num']) for r in part]
    regular=[c for c in calls if c['requested_chunk']==32 and not ('canary' in c['label'] and case.get('canary_strided'))]
    special=[c for c in calls if c['requested_chunk']==32 and 'canary' in c['label'] and case.get('canary_strided')]
    controls=[c for c in calls if c['requested_chunk']==64]
    assert regular and controls and len(regular)+len(special)+len(controls)==len(calls)
    candidates=[]
    # The total-row equation bounds this finite search without timing guesses.
    for size in range(1,total//len(regular)+1):
        remainder=total-3*len(controls)-size*len(regular)
        if special:
            if remainder<=0 or remainder%len(special):continue
            special_size=remainder//len(special)
        else:
            if remainder:continue
            special_size=0
        cursor=0;dut=None;canary=None;indexes=[];valid=True
        for call in calls:
            is_control=call['requested_chunk']==64
            is_special='canary' in call['label'] and case.get('canary_strided')
            n=3 if is_control else special_size if is_special else size
            part=rows[cursor:cursor+n];idx=list(range(cursor,cursor+n));cursor+=n
            if len(part)!=n:valid=False;break
            if is_control:
                if not all(r['Op Name'].endswith('_'+s+'_'+s) for r,s in zip(part,c64)):valid=False;break
            else:
                observed=pattern(part)
                if is_special:
                    if canary is None:canary=observed
                    if canary!=observed:valid=False;break
                else:
                    if dut is None:dut=observed
                    if dut!=observed:valid=False;break
            indexes.append(idx)
        if valid and cursor==total:candidates.append((indexes,size,special_size))
    assert len(candidates)==1,('complete-task segmentation must be unique',[(d,s) for _,d,s in candidates])
    indexes,size,special_size=candidates[0]
    assert [i for chunk in indexes for i in chunk]==list(range(total))
    return indexes,dict(method=__doc__,unique=True,complete_DUT_tasks=size,strided_canary_tasks=special_size,
        raw_tasks=total,call_count=len(calls),all_rows_consumed=True,no_timestamp_widening=True)
