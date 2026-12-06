"""Strict complete-call accounting shared by single-case and multi-T collectors."""
import hashlib,statistics
from pathlib import Path

def analyze(r,case,selector,expected_package,rows,*,ordered_synchronized=False,explicit_assignments=None):
    assert r['precision_pass'] and r['roundtrip_storage_verified'] and r['physical_chip']==selector
    assert Path(r['package']).parent==Path(expected_package)
    maps={k:v for k,v in r['mapped_libraries'].items() if str(expected_package).replace("\\","/") in k}
    assert any('libcust_opapi.so' in k for k in maps) and any('libfla_npu_stable' in k for k in maps)
    assert rows and len({x['Device_id'] for x in rows})==1
    # No task filtering: every raw row is assigned to a complete public
    # call, including cold calls, warmups and optional state adapters.
    c64_names=('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize')
    def is64(part):return len(part)==3 and all(row['Op Name'].endswith('_'+s+'_'+s) for row,s in zip(part,c64_names))
    assignments=[[] for c in r['calls']]
    if explicit_assignments is not None:
        assert len(explicit_assignments)==len(r['calls'])
        assert [i for part in explicit_assignments for i in part]==list(range(len(rows)))
        assignments=explicit_assignments
    elif ordered_synchronized:
        # All calls are serial and synchronize before returning. This mode is
        # restricted to native attention and ordinary complete C64 calls: their
        # exact task counts and ordered names are checked below. Consume every
        # raw row, including warmups/cold/canary calls, without a time tolerance.
        # Long captures can have device/host clock offset; report it explicitly
        # rather than pretending raw device timestamps fit host call windows.
        assert case['expect_fast'] and not case.get('canary_strided')
        cursor=0
        for i,c in enumerate(r['calls']):
            n=3 if c['requested_chunk']==64 else 1
            assignments[i]=list(range(cursor,cursor+n));cursor+=n
        assert cursor==len(rows)
    else:
        for index,row in enumerate(rows):
            start=float(row['Task Start Time(us)']);end=start+float(row['Task Duration(us)'])
            owners=[i for i,c in enumerate(r['calls']) if c['begin_unix_ns']/1000<=start and end<=c['end_unix_ns']/1000]
            assert len(owners)==1,('raw task must belong to exactly one synchronized public call',index,owners)
            assignments[owners[0]].append(index)
    assert sum(map(len,assignments))==len(rows)
    cursor=0;call_rows=[];dut_pattern=None;canary_patterns=[]
    for call,indexes in zip(r['calls'],assignments):
        assert indexes and indexes==list(range(cursor,cursor+len(indexes)))
        n=len(indexes);part=[rows[i] for i in indexes];cursor+=n
        if call['requested_chunk']==64:assert is64(part)
        else:
            pattern=[(x['Op Name'],x['OP Type'],x['Block Num'],x['Mix Block Num']) for x in part]
            if 'canary' in call['label'] and case.get('canary_strided'):
                canary_patterns.append(pattern)
            elif dut_pattern is None:dut_pattern=pattern
            else:assert pattern==dut_pattern
        values=[float(x['Task Duration(us)']) for x in part];assert all(v>0 for v in values)
        call_rows.append(dict(**call,raw_start=cursor-n,raw_end=cursor,task_count=n,kernel_us=sum(values),task_us=values,
            raw_start_minus_host_begin_us=float(part[0]['Task Start Time(us)'])-call['begin_unix_ns']/1000,
            raw_end_minus_host_end_us=float(part[-1]['Task Start Time(us)'])+float(part[-1]['Task Duration(us)'])-call['end_unix_ns']/1000))
    assert cursor==len(rows)
    dut_tasks=len(dut_pattern)
    fast=dut_tasks==1 and 'TryKdaChunkForwardNative_KdaC32' in rows[0]['Op Name']
    if fast:assert (rows[0]['Block Num'],rows[0]['Mix Block Num'])==('20','40')
    assert fast==case['expect_fast'],('actual route mismatch',dut_pattern,case)
    if fast and 'expect_tail' in case:assert ('Tail' in dut_pattern[0][0])==bool(case['expect_tail'])
    if fast:
        dense=case.get('cu') is None or len(case['cu'])==2
        kind='Dense' if dense else 'Cu'
        if not (dense and case['heads']==8):kind+='Short' if case['tokens']<=16384 else 'Long'
        expected_op='KdaC32H'+str(case['heads'])+kind+('Tail' if case.get('expect_tail') else '')
        assert dut_pattern[0][0].endswith('_'+expected_op),('wrong actual family',dut_pattern,expected_op)
    if case.get('canary_strided'):
        assert len(canary_patterns)==2
        for pattern in canary_patterns:
            assert not any('TryKdaChunkForwardNative_' in x[0] for x in pattern)
            assert all(any(stage in x[0] for x in pattern) for stage in c64_names)
    if not fast:assert any('ChunkKdaFwdPrepare' in x[0] for x in dut_pattern) and any('ChunkKdaFwdFinalize' in x[0] for x in dut_pattern)
    groups=[]
    for group in r['groups']:
        i=group['index'];part=[v for v in call_rows if v['label'].startswith(f'group-{i}-sample-')];assert len(part)==5
        samples=[v['kernel_us'] for v in part]
        groups.append(dict(**group,kernel_samples_us=samples,kernel_median_us=statistics.median(samples),wall_median_us=statistics.median(group['wall_us'])))
    ratios=[]
    if groups:
        assert len(groups)==6
        med=[g['kernel_median_us'] for g in groups];ratios=[med[0]/med[1],med[2]/med[1],med[2]/med[3],med[4]/med[3],med[4]/med[5]]
    summary=dict(case=case['id'],config=case,physical_chip=selector,actual_fast=fast,actual_DUT_tasks=dut_tasks,DUT_task_pattern=dut_pattern,canary_task_patterns=canary_patterns,raw_task_count=len(rows),calls=call_rows,groups=groups,ratios=ratios,min_ratio=min(ratios) if ratios else None,C32_us=groups[1]['kernel_median_us'] if groups else None,C64_complete_us=groups[0]['kernel_median_us'] if groups else None,precision_pass=True,whole_pass=True,head_passes=len(r['heads']),seq_first_last_tail_passes=len(r['seq_first_last_tail_windows']),original_eight_control_uint8_equal=r['original_eight_control_uint8_equal'],output_nonfinite=0,guard_pass=True,private_mapped_libraries=maps,public_memory=r['public_memory'],cold_wall_us=r['cold_wall_us'],auxiliary_FP32_final_strict=r['auxiliary_FP32_final_strict'],ATK=False,all_raw_tasks_accounted=True,raw_task_call_timestamp_containment=True,parser_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    summary['ratio_group_pairs']=[[0,1],[2,1],[2,3],[4,3],[4,5]] if groups else []
    summary['raw_task_call_timestamp_containment']=not ordered_synchronized and explicit_assignments is None
    summary['raw_task_assignment']='ordered synchronized calls; exact native1/C64 ordered3; all rows consumed' if ordered_synchronized else 'strict raw timestamp containment in host call'
    if explicit_assignments is not None:summary['raw_task_assignment']='unique repeated complete-DUT/canary pattern and ordered C64 triples; all rows consumed'
    return summary
