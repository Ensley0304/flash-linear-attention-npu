#!/usr/bin/env python3
"""Check the normal public Python/Stable/ACLNN call on original saved raw inputs.

No private launch or tensor output injection. Public output allocation is internal;
repeated equality below is not a claim of a public poison test.
"""
import argparse,ctypes,hashlib,json,os,re,subprocess,sys,time
from pathlib import Path
from selected_contract import ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--expected-package',type=Path,required=True)
    p.add_argument('--expect-direct-uint8',action='store_true')
    p.add_argument('--timing-probe',action='store_true',help='representative warm2/repeat5 C32 and complete C64, not final A/B/A acceptance')
    a=p.parse_args()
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
    cuts=[0,case['tokens']//8,3*case['tokens']//8,case['tokens']] if case['varlen'] else None
    kwargs=dict(layout='BSND',initial_state=None,output_final_state=False,cu_seqlens=cuts,chunk_indices=None,
        safe_gate=True,lower_bound=-5.,use_gate_in_kernel=True,A_log=alog,dt_bias=dt,
        disable_recompute=False,return_intermediate_states=False,state_v_first=False,epsilon=1e-6,
        use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,allow_neg_eigval=False,use_exp2=True)
    correctness_begin=time.monotonic();outputs=[];walls=[]
    for _ in range(2):
        at=time.monotonic();result=chunk_kda_fwd(q,k,v,g,beta,128**-.5,32,**kwargs);torch.npu.synchronize()
        walls.append((time.monotonic()-at)*1e6);outputs.append(result[0].cpu())
    correctness_end=time.monotonic();actual=outputs[-1]
    assert actual.shape==raw[0].shape and actual.dtype==torch.bfloat16 and torch.isfinite(actual).all()
    equal=lambda x,y:torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    assert equal(*outputs),'two normal public calls differ'
    direct_equal=equal(actual,ctx['candidate_output'])
    timing={}
    if a.timing_probe:
        measurement_begin=time.monotonic()
        def call(chunk):
            return chunk_kda_fwd(q,k,v,g,beta,128**-.5,chunk,**kwargs)
        for chunk in (32,64):
            for _ in range(2):call(chunk)
            torch.npu.synchronize();samples=[]
            for _ in range(5):
                at=time.monotonic();timed=call(chunk);torch.npu.synchronize();samples.append((time.monotonic()-at)*1e6)
            if chunk==32:assert equal(actual,timed[0].cpu()),'public timed attention differs'
            timing['c'+str(chunk)+'_wall_us']=samples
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
    mixed=compare(actual,expected,'attn_out');mapped={}
    for line in Path('/proc/self/maps').read_text().splitlines():
        path=line.split()[-1]
        if path.startswith('/') and any(x in path for x in ('fla_npu','libcust_','liboptiling')) and Path(path).is_file():
            mapped[path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    payload=dict(case=case,inputs=raw,actual_output=actual,golden_output=expected.float(),spec=spec)
    torch.save(payload,a.output/'actual-and-original-golden.pt')
    report=dict(scope='normal public chunk_kda_fwd, original raw inputs and original FP64/mixed; not ATK',case=case['id'],
        package=str(fla_npu.__file__),physical_chip=phy,repeat_uint8_equal=True,direct_uint8_equal=direct_equal,
        direct_uint8_required=a.expect_direct_uint8,
        public_poison_test=False,output_nonfinite=0,original_mixed=mixed,original_rule=rule,precision_pass=mixed['result'],
        requested_final_state=False,wall_us=walls,correctness_windows=[dict(begin_monotonic=correctness_begin,end_monotonic=correctness_end)],
        native_env=os.getenv('KDA_A3_C32_NATIVE'),custom_opp=os.getenv('ASCEND_CUSTOM_OPP_PATH'),
        opapi_libraries=os.getenv('FLA_NPU_OP_API_LIBS'),mapped_libraries=mapped,
        python=sys.version,python_executable=sys.executable,python_prefix=sys.prefix,torch=torch.__version__,torch_npu=torch_npu.__version__,
        timing_probe=a.timing_probe,timing_probe_data=timing,
        validator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(case=case['id'],precision_pass=mixed['result'],direct_uint8_equal=direct_equal,wall_us=walls)),flush=True)
    assert mixed['result']
    if a.expect_direct_uint8:assert direct_equal,'public attention differs from frozen direct control; actual tensors and original FP64 result saved'

if __name__=='__main__':main()
