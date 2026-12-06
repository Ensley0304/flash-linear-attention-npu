#!/usr/bin/env python3
"""Check the normal public Python/Stable/ACLNN call on original saved raw inputs.

The DUT always uses the public API; an optional private G5 FULL is only a separate
historical control. Public output allocation is internal; repeated equality below
is not a claim of a public poison test.
"""
import argparse,ctypes,hashlib,json,os,re,subprocess,sys,time
from pathlib import Path
from selected_contract import ROOT

def tensor_sha(t):
    import torch
    data=memoryview(t.contiguous().view(torch.uint8).numpy()).cast('B')
    h=hashlib.sha256()
    for at in range(0,len(data),1<<20):h.update(data[at:at+(1<<20)])
    return h.hexdigest()

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--expected-package',type=Path,required=True)
    p.add_argument('--expect-direct-uint8',action='store_true')
    p.add_argument('--timing-probe',action='store_true',help='representative warm2/repeat5 C32 and complete C64, not final A/B/A acceptance')
    p.add_argument('--paired-brackets',action='store_true',help='C64/C32/C64 then C32/C64/C32; warm2/repeat5 for each group')
    p.add_argument('--reference-inputs',action='store_true',help='retain input storage hashes and immutable context path instead of duplicating inputs')
    p.add_argument('--g5-baseline-build',type=Path,help='optional exact historical FULL control; public DUT remains unchanged')
    a=p.parse_args()
    if a.timing_probe and a.paired_brackets:p.error('choose one timing mode')
    if a.g5_baseline_build and not a.paired_brackets:p.error('G5 control requires the complete paired brackets')
    if a.output.exists():p.error('use a fresh output directory')
    a.output.mkdir(parents=True);(a.output/'validator.py').write_bytes(Path(__file__).read_bytes())
    selector=os.environ.get('ASCEND_RT_VISIBLE_DEVICES','');assert re.fullmatch(r'\d+',selector)
    phy=int(selector);assert phy not in (0,13)
    def occupied():
        r=subprocess.check_output(['npu-smi','info','-t','proc-mem','-i',str(phy//2),'-c',str(phy%2)],text=True)
        return bool(re.search(r'Process id:\s*\d+',r))
    assert not occupied(),'occupied before imports; no NPU context opened'
    import fla_npu
    assert Path(fla_npu.__file__).resolve().parent==a.expected_package.resolve()
    import torch
    import torch_npu
    from fla_npu.ops.ascendc import chunk_kda_fwd
    torch.set_num_threads(1)
    begin=time.monotonic();clean=None
    while True:
        if occupied():clean=None
        elif clean is None:clean=time.monotonic()
        elif time.monotonic()-clean>=3:break
        if time.monotonic()-begin>600:raise RuntimeError('bounded idle wait; no context opened')
        time.sleep(.5)
    torch.npu.set_device(0);assert torch.npu.get_device_name(0)=='Ascend910_9362'
    acl=ctypes.CDLL('libascendcl.so');acl.aclrtSetOpExecuteTimeOutWithMs.argtypes=[ctypes.c_uint32]
    assert acl.aclrtSetOpExecuteTimeOutWithMs(30000)==0
    ctx=torch.load(a.context,map_location='cpu',weights_only=False)
    assert ctx['model_case'] and not ctx['weak'] and ctx['diagnostic_tokens'] is None
    case=ctx['case'];assert case['heads'] in (4,8) and case['tokens'] in (16384,131072)
    raw=ctx['inputs'];q,k,v,g,beta,alog,dt=[x.npu() for x in raw[:7]]
    input_sha={name:tensor_sha(x) for name,x in zip(('q','k','v','g','beta','alog','dt','initial'),raw)}
    actual_input_sha={name:tensor_sha(x.cpu()) for name,x in zip(('q','k','v','g','beta','alog','dt'),(q,k,v,g,beta,alog,dt))}
    assert all(input_sha[name]==sha for name,sha in actual_input_sha.items())
    cuts=[0,case['tokens']//8,3*case['tokens']//8,case['tokens']] if case['varlen'] else None
    kwargs=dict(layout='BSND',initial_state=None,output_final_state=False,cu_seqlens=cuts,chunk_indices=None,
        safe_gate=True,lower_bound=-5.,use_gate_in_kernel=True,A_log=alog,dt_bias=dt,
        disable_recompute=False,return_intermediate_states=False,state_v_first=False,epsilon=1e-6,
        use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,allow_neg_eigval=False,use_exp2=True)
    resident_before_public=int(torch.npu.memory_allocated(0));torch.npu.reset_peak_memory_stats(0)
    correctness_begin=time.monotonic();outputs=[];walls=[]
    for _ in range(2):
        at=time.monotonic();result=chunk_kda_fwd(q,k,v,g,beta,128**-.5,32,**kwargs);torch.npu.synchronize()
        walls.append((time.monotonic()-at)*1e6);outputs.append(result[0].cpu())
    correctness_end=time.monotonic();actual=outputs[-1]
    public_memory=dict(scope='torch NPU allocator around two normal public calls, includes previous result until assignment; excludes later G5/C64',
        resident_before_bytes=resident_before_public,peak_allocated_bytes=int(torch.npu.max_memory_allocated(0)),
        peak_reserved_bytes=int(torch.npu.max_memory_reserved(0)),allocated_after_bytes=int(torch.npu.memory_allocated(0)))
    assert actual.shape==raw[0].shape and actual.dtype==torch.bfloat16 and torch.isfinite(actual).all()
    equal=lambda x,y:torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    assert equal(*outputs),'two normal public calls differ'
    direct_equal=equal(actual,ctx['candidate_output'])
    g5=None;g5_output=None;g5_windows=[]
    if a.g5_baseline_build:
        from public_g5_control import G5Control
        (a.output/'public_g5_control.py').write_bytes(Path(__file__).with_name('public_g5_control.py').read_bytes())
        g5=G5Control(torch,a.g5_baseline_build,case,(q,k,v,g,beta,alog,dt),raw[7])
        start=time.monotonic();g5.launch();g5_output=g5.actual()
        g5_windows=[dict(begin_monotonic=start,end_monotonic=time.monotonic())]
        assert torch.isfinite(g5_output).all()
    timing={}
    if a.timing_probe or a.paired_brackets:
        measurement_begin=time.monotonic()
        def call(chunk):
            return chunk_kda_fwd(q,k,v,g,beta,128**-.5,chunk,**kwargs)
        chunks=(64,32,64,32,64,32) if a.paired_brackets else (32,64)
        groups=[]
        g5_groups=[]
        def g5_group(label):
            start=time.monotonic()
            for _ in range(2):g5.launch()
            samples=[]
            for _ in range(5):
                at=time.monotonic();g5.launch();samples.append((time.monotonic()-at)*1e6)
            assert equal(g5_output,g5.actual()),'G5 timed attention differs from its actual correctness output'
            g5_groups.append(dict(label=label,warmup=2,repeat=5,wall_us=samples,begin_monotonic=start,end_monotonic=time.monotonic()))
        if g5:g5_group('before')
        for number,chunk in enumerate(chunks):
            if g5 and number==3:g5_group('after')
            if g5 and number==4:g5_group('middle')
            group_begin=time.monotonic()
            for _ in range(2):call(chunk)
            torch.npu.synchronize();samples=[]
            for _ in range(5):
                at=time.monotonic();timed=call(chunk);torch.npu.synchronize();samples.append((time.monotonic()-at)*1e6)
            if chunk==32:assert equal(actual,timed[0].cpu()),'public timed attention differs'
            timing['c'+str(chunk)+'_wall_us']=samples
            groups.append(dict(index=number,chunk=chunk,warmup=2,repeat=5,wall_us=samples,
                begin_monotonic=group_begin,end_monotonic=time.monotonic()))
        timing['groups']=groups
        timing['g5_groups']=g5_groups
        timing['measurement_windows']=[dict(begin_monotonic=measurement_begin,end_monotonic=time.monotonic())]
    sys.path[:0]=[str(ROOT/'tests/atk/chunk_kda_fwd'),str(ROOT/'tests')]
    from executor_chunk_kda_fwd import _PreparedInputs,_reference_impl
    from kda_mixed_tolerance import comparator
    prepared=_PreparedInputs(q=raw[0].double(),k=raw[1].double(),v=raw[2].double(),g=raw[3].double(),
        beta=raw[4].double(),A_log=raw[5].double(),dt_bias=raw[6].double(),initial_state=None,
        cu_seqlens=cuts,chunk_indices=None,seed=20261201)
    spec=dict(layout='BSND',T=case['tokens'],HV=case['heads'],K=128,chunk_size=32,scale=128**-.5,
        safe_gate=True,lower_bound=-5.,use_gate_in_kernel=True,use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,epsilon=1e-6,output_final_state=False,
        disable_recompute=False,return_intermediate_states=False,state_v_first=False)
    expected=_reference_impl(prepared,spec)[0];compare,rule=comparator(ROOT/'tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json')
    mixed=compare(actual,expected,'attn_out')
    g5_mixed=compare(g5_output,expected,'historical_G5_attention') if g5 else None
    assert rule['sha256']=='a817e2281cc4b541481ca9f943ff3d2359d71a2866072ae510e71631f37e3ab2'
    heads=[dict(head=head,original_mixed=compare(actual[:,:,head].contiguous(),expected[:,:,head].contiguous(),'head_'+str(head))) for head in range(case['heads'])]
    spans=list(zip(cuts,cuts[1:])) if cuts else [(0,case['tokens'])];windows=[]
    for seq,(start,end) in enumerate(spans):
        for head in range(case['heads']):
            for count in (1,2,4,8):
                finish=min(end,start+count*32)
                windows.append(dict(sequence=seq,head=head,chunks=count,start=start,end=finish,
                    original_mixed=compare(actual[:,start:finish,head].contiguous(),expected[:,start:finish,head].contiguous(),f'boundary_{seq}_{head}_{count}')))
    negative=[]
    if case['id']=='h4-t16384-dense':
        negative.append(dict(kind='all_zero',original_mixed=compare(torch.zeros_like(actual),expected,'negative_zero')))
        wrong=actual.clone();wrong[:,:,0].zero_()
        negative.append(dict(kind='missing_head0',original_mixed=compare(wrong,expected,'negative_missing_head0')))
        assert all(not x['original_mixed']['result'] for x in negative)
    passed=mixed['result'] and all(x['original_mixed']['result'] for x in heads+windows)
    mapped={}
    for line in Path('/proc/self/maps').read_text().splitlines():
        path=line.split()[-1]
        if path.startswith('/') and any(x in path for x in ('fla_npu','libcust_','liboptiling')) and Path(path).is_file():
            mapped[path]=file_sha(path)
    payload=dict(case=case,actual_output=actual,golden_output=expected.float(),spec=spec,
        input_sha256=input_sha,actual_NPU_input_sha256=actual_input_sha,context_path=str(a.context.resolve()),context_sha256=file_sha(a.context))
    if not a.reference_inputs:payload['inputs']=raw
    if g5:payload['G5_actual_output']=g5_output
    target=a.output/'actual-and-original-golden.pt';torch.save(payload,target)
    reread=torch.load(target,map_location='cpu',weights_only=False)
    storage_sha={key:tensor_sha(payload[key]) for key in ('actual_output','golden_output',*(['G5_actual_output'] if g5 else []))}
    assert all(tensor_sha(reread[key])==sha for key,sha in storage_sha.items())
    report=dict(scope='normal public chunk_kda_fwd, original raw inputs and original FP64/mixed; not ATK',case=case['id'],
        package=str(fla_npu.__file__),physical_chip=phy,repeat_uint8_equal=True,direct_uint8_equal=direct_equal,
        direct_uint8_required=a.expect_direct_uint8,
        public_poison_test=False,output_nonfinite=0,original_mixed=mixed,original_rule=rule,precision_pass=passed,
        heads=heads,boundary_windows=windows,negative_controls=negative,fresh_original_FP64=True,
        input_sha256=input_sha,actual_NPU_input_sha256=actual_input_sha,tensor_storage_sha256=storage_sha,
        roundtrip_storage_verified=True,context_path=payload['context_path'],context_sha256=payload['context_sha256'],
        actual_and_golden_file_sha256=file_sha(target),inputs_duplicated=not a.reference_inputs,
        requested_final_state=False,wall_us=walls,correctness_windows=[dict(begin_monotonic=correctness_begin,end_monotonic=correctness_end)],
        public_memory=public_memory,G5_identity=g5.identity if g5 else None,G5_original_mixed=g5_mixed,G5_correctness_windows=g5_windows,
        native_env=os.getenv('KDA_A3_C32_NATIVE'),custom_opp=os.getenv('ASCEND_CUSTOM_OPP_PATH'),
        opapi_libraries=os.getenv('FLA_NPU_OP_API_LIBS'),mapped_libraries=mapped,
        python=sys.version,python_executable=sys.executable,python_prefix=sys.prefix,torch=torch.__version__,torch_npu=torch_npu.__version__,
        timing_probe=a.timing_probe,paired_brackets=a.paired_brackets,timing_probe_data=timing,
        validator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(case=case['id'],precision_pass=mixed['result'],direct_uint8_equal=direct_equal,wall_us=walls)),flush=True)
    assert passed
    if g5:assert g5_mixed['result']
    if a.expect_direct_uint8:assert direct_equal,'public attention differs from frozen direct control; actual tensors and original FP64 result saved'

if __name__=='__main__':main()
