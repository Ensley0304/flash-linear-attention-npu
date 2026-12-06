#!/usr/bin/env python3
"""One actual public C32 dynamic-length request, original FP64/case508 mixed.

CPU reference tensors are never uploaded. The DUT receives only the unchanged
seven raw inputs and optional caller initial state. C64 is a separate full call.
"""
import argparse,ctypes,dataclasses,hashlib,json,os,re,subprocess,sys,time
from pathlib import Path
from selected_contract import ROOT
from validate_public_native import tensor_sha,file_sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('case-json','expected-package','output','input-bank'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('use a fresh output directory')
    a.output.mkdir(parents=True)
    (a.output/'validator.py').write_bytes(Path(__file__).read_bytes())
    case=json.loads(a.case_json.read_text());h,t=case['heads'],case['tokens']
    assert h in (4,8) and t>0
    selector=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','');assert re.fullmatch(r'\d+',selector)
    physical=int(selector);assert physical not in (0,13)
    def pids():
        value=subprocess.check_output(['npu-smi','info','-t','proc-mem','-i',str(physical//2),'-c',str(physical%2)],text=True)
        return [int(v) for v in re.findall(r'Process id:\s*(\d+)',value)]
    def occupied():return any(pid!=os.getpid() for pid in pids())
    entry_pids=pids();owned_context_on_entry=os.getpid() in entry_pids
    assert all(pid==os.getpid() for pid in entry_pids),'foreign occupancy before imports; no new device context opened'
    fs=os.statvfs(a.output);is_root=os.geteuid()==0
    usable=(fs.f_bfree if is_root else fs.f_bavail)*fs.f_frsize
    assert usable>=16*1024**3,'less than16GiB usable for the actual execution UID'
    storage=dict(euid=os.geteuid(),ordinary_available_bytes=fs.f_bavail*fs.f_frsize,
        filesystem_free_bytes=fs.f_bfree*fs.f_frsize,usable_bytes=usable,
        policy='existing privileged root may use its reserved blocks; no filesystem setting changed')
    import fla_npu
    assert Path(fla_npu.__file__).resolve().parent==a.expected_package.resolve()
    import torch
    import torch_npu
    from fla_npu.ops.ascendc import chunk_kda_fwd
    torch.set_num_threads(1)
    sys.path[:0]=[str(ROOT/'tests/atk/chunk_kda_fwd'),str(ROOT/'tests')]
    from executor_chunk_kda_fwd import _prepare_inputs,_PreparedInputs,_reference_impl
    from kda_mixed_tolerance import comparator
    template=next(x for x in json.loads((ROOT/'tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json').read_text()) if x['id']==508)
    spec=json.loads(template['inputs'][2]['range_values'])
    cu=case.get('cu');initial=bool(case.get('initial',False));final=bool(case.get('final',False))
    spec.update(B=1,H=h,HV=h,K=128,V=128,T=t,layout='BSND',chunk_size=32,seed=20261201,
        q_dtype='bf16',g_dtype='fp32',beta_dtype='fp32',data_profile='chunk32_fused',
        use_gate_in_kernel=True,safe_gate=True,lower_bound=-5.,dt_bias=True,
        use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,epsilon=1e-6,
        allow_neg_eigval=False,use_exp2=True,state_v_first=False,initial_state=initial,
        output_final_state=final,disable_recompute=False,return_intermediate_states=False,
        explicit_chunk_indices=False,cu_seqlens=','.join(map(str,cu)) if cu is not None else None,scale=128**-.5)
    made=_prepare_inputs(spec,torch.empty(1,dtype=torch.bfloat16),torch.empty(1),high_precision=False,seed=20261201)
    names=('q','k','v','g','beta','alog','dt')
    raw=[made.q,made.k,made.v,made.g,made.beta,made.A_log,made.dt_bias]
    control=None;original_initial_sha=None
    if case.get('source_context'):
        ctx=torch.load(case['source_context'],map_location='cpu',weights_only=False)
        assert ctx['model_case'] and not ctx['weak'] and ctx['diagnostic_tokens'] is None
        assert ctx['case']['heads']==h and ctx['case']['tokens']==t and ctx['cu_seqlens']==cu
        assert all(tensor_sha(x)==tensor_sha(y) for x,y in zip(raw,ctx['inputs'][:7])),'original input factory changed'
        raw=ctx['inputs'][:7];control=ctx['candidate_output'];original_initial_sha=tensor_sha(ctx['inputs'][7])
    raw_sha={name:tensor_sha(value) for name,value in zip(names,raw)}
    a.input_bank.mkdir(parents=True,exist_ok=True)
    bank=a.input_bank/f'h{h}-t{t}-s20261201.pt'
    if bank.exists():
        stored=torch.load(bank,map_location='cpu',weights_only=False)
        assert stored['input_sha256']==raw_sha
    else:
        torch.save(dict(raw_inputs=raw,input_sha256=raw_sha,seed=20261201,profile='original case508 chunk32_fused'),bank)
    # Fresh original FP64 from the actual quantized raw tensors. Reference is
    # computed before this case's DUT and is never a device argument. A finite
    # multi-T job may already own the same context from its preceding case.
    reference_start=time.monotonic()
    prepared=_PreparedInputs(q=raw[0].double(),k=raw[1].double(),v=raw[2].double(),g=raw[3].double(),
        beta=raw[4].double(),A_log=raw[5].double(),dt_bias=raw[6].double(),
        initial_state=made.initial_state.double() if initial else None,cu_seqlens=cu,chunk_indices=None,seed=20261201)
    expected=_reference_impl(prepared,spec)
    assert expected[0].dtype==torch.float64
    compare,rule=comparator(ROOT/'tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json')
    assert rule['sha256']=='a817e2281cc4b541481ca9f943ff3d2359d71a2866072ae510e71631f37e3ab2' and rule['source_case_id']==508
    reference_seconds=time.monotonic()-reference_start
    begin=time.monotonic();clean=None
    while True:
        if occupied():clean=None
        elif clean is None:clean=time.monotonic()
        elif time.monotonic()-clean>=3:break
        if time.monotonic()-begin>90:raise RuntimeError('bounded idle wait expired; no context opened')
        time.sleep(.5)
    torch.npu.set_device(0);assert torch.npu.get_device_name(0)=='Ascend910_9362'
    acl=ctypes.CDLL('libascendcl.so');acl.aclrtSetOpExecuteTimeOutWithMs.argtypes=[ctypes.c_uint32]
    assert acl.aclrtSetOpExecuteTimeOutWithMs(30000)==0
    device_raw=[value.npu() for value in raw]
    actual_input_sha={name:tensor_sha(value.cpu()) for name,value in zip(names,device_raw)}
    assert actual_input_sha==raw_sha
    device_initial=made.initial_state.npu() if initial else None
    initial_sha=tensor_sha(made.initial_state) if initial else None
    kwargs=dict(layout='BSND',initial_state=device_initial,output_final_state=final,cu_seqlens=cu,chunk_indices=None,
        safe_gate=True,lower_bound=-5.,use_gate_in_kernel=True,A_log=device_raw[5],dt_bias=device_raw[6],
        disable_recompute=False,return_intermediate_states=False,state_v_first=False,epsilon=1e-6,
        use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,allow_neg_eigval=False,use_exp2=True)
    calls=[];groups=[]
    def call(chunk,label,options=None):
        opts=kwargs if options is None else options
        mono=time.monotonic();unix=time.time_ns();start=time.perf_counter_ns()
        value=chunk_kda_fwd(*device_raw[:5],128**-.5,chunk,**opts)
        torch.npu.synchronize();elapsed=(time.perf_counter_ns()-start)/1000
        calls.append(dict(label=label,requested_chunk=chunk,begin_monotonic=mono,end_monotonic=time.monotonic(),
            begin_unix_ns=unix,end_unix_ns=time.time_ns(),wall_us=elapsed))
        return value,elapsed
    resident=int(torch.npu.memory_allocated(0));torch.npu.reset_peak_memory_stats(0)
    copies=[];state_copies=[];cold_walls=[]
    for i in range(2):
        result,wall=call(32,'DUT-correctness-'+str(i));cold_walls.append(wall)
        assert len(result)==12 and all(value is None for value in result[2:11])
        assert result[-1] is device_initial
        copies.append(result[0].cpu())
        if final:state_copies.append(result[1].cpu())
        else:assert result[1] is None
    memory=dict(scope='torch allocator around two public C32 calls; before C64',resident_before_bytes=resident,
        peak_allocated_bytes=int(torch.npu.max_memory_allocated(0)),peak_reserved_bytes=int(torch.npu.max_memory_reserved(0)))
    equal=lambda x,y:torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    assert equal(*copies) and torch.isfinite(copies[-1]).all()
    if final:assert equal(*state_copies) and torch.isfinite(state_copies[-1]).all()
    actual=copies[-1];state=state_copies[-1] if final else None
    if control is not None:assert equal(actual,control),'original eight output changed from its frozen control'
    ref_opts=dict(kwargs);reference_cu_compacted=False
    if cu is not None and any(a==b for a,b in zip(cu,cu[1:])):
        # The ordinary C64 public wrapper rejects empty cu with its norm switches.
        # Removing no-token sequences changes no raw token. A stateful control
        # independently compacts caller initial rows and restores final rows.
        ref_opts['cu_seqlens']=list(dict.fromkeys(cu));reference_cu_compacted=True
        if initial:
            active=[seq for seq,(start,end) in enumerate(zip(cu,cu[1:])) if start<end]
            # Build the independent C64 control's state on CPU. It receives
            # only caller initial data, never any DUT result or FP64 golden.
            ref_opts['initial_state']=made.initial_state[active].contiguous().npu()
    do_reference=True
    reference_actual=None;reference_state=None;reference_state_equal=None
    if do_reference:
        value,_=call(64,'C64-correctness',ref_opts);reference_actual=value[0].cpu()
        assert torch.isfinite(reference_actual).all()
        if final:
            reference_state=value[1].cpu()
            if reference_cu_compacted:
                restored=made.initial_state.clone() if initial else torch.zeros_like(state)
                active=[seq for seq,(start,end) in enumerate(zip(cu,cu[1:])) if start<end]
                restored[active]=reference_state;reference_state=restored
            reference_state_equal=equal(state,reference_state)
            assert reference_state_equal,'C32 fallback final state differs from complete C64 control'
    if case.get('performance',False):
        assert do_reference
        for index,chunk in enumerate((64,32,64,32,64,32)):
            opts=ref_opts if chunk==64 else kwargs
            for j in range(2):call(chunk,f'group-{index}-warm-{j}',opts)
            walls=[]
            for j in range(5):
                value,wall=call(chunk,f'group-{index}-sample-{j}',opts);walls.append(wall)
            assert equal(value[0].cpu(),reference_actual if chunk==64 else actual)
            groups.append(dict(index=index,requested_chunk=chunk,warmup=2,repeat=5,wall_us=walls))
    if initial:assert tensor_sha(device_initial.cpu())==initial_sha,'caller initial state was mutated'
    rejections=[]
    if case.get('rejections',False):
        from public_dynamic_rejections import check as reject
        (a.output/'public_dynamic_rejections.py').write_bytes(Path(__file__).with_name('public_dynamic_rejections.py').read_bytes())
        rejections=reject(chunk_kda_fwd,torch,device_raw,kwargs)
    poison=[]
    if case.get('poison',False):
        from public_dynamic_canary import check
        (a.output/'public_dynamic_canary.py').write_bytes(Path(__file__).with_name('public_dynamic_canary.py').read_bytes())
        strided=bool(case.get('canary_strided'))
        # A strided output deliberately selects the complete C64 adapter.
        # Compare its bits with that independent public C64 control, while
        # both ordinary C32 and C64 retain their original FP64/mixed checks.
        poison=check(torch,device_raw,device_initial,cu,reference_actual if strided else actual,
            reference_state if strided and final else state,calls,strided=strided)
        for item in poison:item['expected_control']='public C64' if strided else 'public C32 DUT'
        if initial:assert tensor_sha(device_initial.cpu())==initial_sha
    whole=compare(actual,expected[0],'attention')
    heads=[dict(head=i,mixed=compare(actual[:,:,i].contiguous(),expected[0][:,:,i].contiguous(),f'head_{i}')) for i in range(h)]
    spans=list(zip(cu,cu[1:])) if cu is not None else [(0,t)];windows=[]
    for seq,(start,end) in enumerate(spans):
        if start==end:continue
        for head in range(h):
            for width in (32,64,128,256):
                for side,left,right in (('first',start,min(end,start+width)),('last',max(start,end-width),end)):
                    windows.append(dict(seq=seq,head=head,side=side,width=width,start=left,end=right,
                        mixed=compare(actual[:,left:right,head].contiguous(),expected[0][:,left:right,head].contiguous(),f'{seq}_{head}_{side}_{width}')))
            for width in (1,31):
                left=max(start,end-width)
                windows.append(dict(seq=seq,head=head,side='tail',width=width,start=left,end=end,
                    mixed=compare(actual[:,left:end,head].contiguous(),expected[0][:,left:end,head].contiguous(),f'{seq}_{head}_tail_{width}')))
    auxiliary=compare(state,expected[1],'final_state_auxiliary_strict') if final else None
    empty_state_equal=[]
    if final:
        for seq,(start,end) in enumerate(spans):
            if start!=end:continue
            wanted=made.initial_state[seq] if initial else torch.zeros_like(state[seq])
            empty_state_equal.append(dict(seq=seq,exact=equal(state[seq],wanted)))
        assert all(x['exact'] for x in empty_state_equal)
    ref_mixed=compare(reference_actual,expected[0],'C64_attention') if do_reference else None
    passed=whole['result'] and all(x['mixed']['result'] for x in heads+windows)
    if do_reference:assert ref_mixed['result']
    negative=[]
    if h==4 and t==8192 and cu is None and not initial:
        zero=compare(torch.zeros_like(actual),expected[0],'negative_zero')
        wrong=actual.clone();wrong[:,:,0].zero_();missing=compare(wrong,expected[0],'negative_missing_head0')
        negative=[dict(kind='zero',mixed=zero),dict(kind='missing_head0',mixed=missing)]
        assert all(not x['mixed']['result'] for x in negative)
    payload=dict(case=case,spec=spec,actual_output=actual,golden_output=expected[0],input_sha256=raw_sha,
        raw_input_bank=str(bank),initial_state=made.initial_state if initial else None)
    if final:payload.update(actual_final_state=state,golden_final_state=expected[1],C64_final_state=reference_state)
    target=a.output/'actual-and-original-golden.pt';torch.save(payload,target)
    reread=torch.load(target,map_location='cpu',weights_only=False)
    keys=['actual_output','golden_output']+(['actual_final_state','golden_final_state','C64_final_state'] if final else [])
    storages={key:tensor_sha(payload[key]) for key in keys}
    assert all(tensor_sha(reread[key])==sha for key,sha in storages.items())
    mapped={}
    for line in Path('/proc/self/maps').read_text().splitlines():
        path=line.split()[-1]
        if path.startswith('/') and any(value in path for value in ('fla_npu','libcust_','liboptiling','libopapi.so')) and Path(path).is_file():mapped[path]=file_sha(path)
    report=dict(scope='normal public requested C32; original FP64/case508 mixed; dynamic stage developer verification',case=case,
        spec=spec,precision_pass=passed,whole=whole,heads=heads,seq_first_last_tail_windows=windows,negative_controls=negative,
        auxiliary_FP32_final_strict=auxiliary,empty_final_exact=empty_state_equal,initial_not_mutated=True,illegal_public_requests=rejections,
        output_nonfinite=0,final_nonfinite=0 if final else None,repeat_uint8_equal=True,public_poison_test=bool(poison),public_poison_canary=poison,
        original_eight_control_uint8_equal=True if control is not None else None,original_diagnostic_initial_sha256=original_initial_sha,
        original_rule=rule,fresh_original_FP64=True,CPU_reference_seconds=reference_seconds,C64_original_mixed=ref_mixed,
        C64_reference_cu_compacted=reference_cu_compacted,C64_reference_performed=do_reference,
        C64_final_state_uint8_equal=reference_state_equal,
        input_sha256=raw_sha,actual_NPU_input_sha256=actual_input_sha,initial_sha256=initial_sha,raw_input_bank=str(bank),raw_input_bank_sha256=file_sha(bank),
        tensor_storage_sha256=storages,roundtrip_storage_verified=True,actual_golden_file_sha256=file_sha(target),
        physical_chip=physical,package=str(fla_npu.__file__),mapped_libraries=mapped,storage=storage,public_memory=memory,
        cold_wall_us=cold_walls,calls=calls,groups=groups,
        python_executable=sys.executable,python_prefix=sys.prefix,torch=torch.__version__,torch_npu=torch_npu.__version__,
        same_owned_context_on_case_entry=owned_context_on_entry,
        original_executor_sha256=file_sha(ROOT/'tests/atk/chunk_kda_fwd/executor_chunk_kda_fwd.py'),
        validator_sha256=file_sha(Path(__file__)))
    # Keep our existing context alive through the unchanged +2s audit window.
    # No card reservation, task filtering or relaxation of the guard.
    grace_start=time.monotonic();time.sleep(max(0.,3.-(grace_start-max(c['end_monotonic'] for c in calls))))
    report['owned_context_post_call_grace']=dict(begin_monotonic=grace_start,end_monotonic=time.monotonic(),minimum_since_last_call_seconds=3.)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(case=case['id'],attention_pass=passed,heads=len(heads),windows=len(windows),auxiliary_final_strict=auxiliary['result'] if final else None)),flush=True)
    assert passed

if __name__=='__main__':main()
