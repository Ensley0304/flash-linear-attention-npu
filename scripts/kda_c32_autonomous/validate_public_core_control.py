#!/usr/bin/env python3
"""Same-process public frozen20/CorePlan20/C64 complete-forward control.

Reuse the independently accepted S1 actual raw input/FP64 storage chain. Only
seven raw inputs reach the NPU. Every call is synchronized and retained.
"""
import argparse,ctypes,json,os,re,subprocess,sys,time
from pathlib import Path
from selected_contract import ROOT
from validate_public_native import tensor_sha,file_sha

def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('matrix','expected-package','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    assert os.environ['OMP_NUM_THREADS']==os.environ['MKL_NUM_THREADS']=='1'
    selector=int(os.environ['ASCEND_RT_VISIBLE_DEVICES']);assert selector not in (0,13)
    def pids():
        text=subprocess.check_output(['npu-smi','info','-t','proc-mem','-i',str(selector//2),'-c',str(selector%2)],text=True)
        return [int(v) for v in re.findall(r'Process id:\s*(\d+)',text)]
    assert not pids(),'foreign occupancy before imports; no context opened'
    import torch,torch_npu,fla_npu
    assert Path(fla_npu.__file__).resolve().parent==a.expected_package.resolve()
    from fla_npu.ops.ascendc import chunk_kda_fwd
    sys.path.insert(0,str(ROOT/'tests'))
    from kda_mixed_tolerance import comparator
    compare,rule=comparator(ROOT/'tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json')
    assert rule['sha256']=='a817e2281cc4b541481ca9f943ff3d2359d71a2866072ae510e71631f37e3ab2'
    torch.set_num_threads(1)
    # Bounded three-second clean interval, no reservation/context reset.
    began=time.monotonic();clean=None
    while True:
        if pids():clean=None
        elif clean is None:clean=time.monotonic()
        elif time.monotonic()-clean>=3:break
        if time.monotonic()-began>90:raise RuntimeError('idle guard expired before SetDevice')
        time.sleep(.5)
    torch.npu.set_device(0);assert torch.npu.get_device_name(0)=='Ascend910_9362'
    acl=ctypes.CDLL('libascendcl.so');acl.aclrtSetOpExecuteTimeOutWithMs.argtypes=[ctypes.c_uint32]
    assert acl.aclrtSetOpExecuteTimeOutWithMs(30000)==0
    matrix=json.loads(a.matrix.read_text());completed=[]
    status=dict(PID=os.getpid(),starttick=Path('/proc/self/stat').read_text().split(') ')[1].split()[19],physical_chip=selector)
    equal=lambda x,y:torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    for case in matrix:
        assert all(pid==os.getpid() for pid in pids()),'foreign process before case'
        out=a.output/case['id'];out.mkdir();write(out/'case.json',case)
        write(a.output/'status.json',dict(status,stage=case['id'],completed=completed))
        source=Path(case['golden_context']);receipt=json.loads(source.with_name('result.json').read_text())
        assert receipt['precision_pass'] and receipt['fresh_original_FP64'] and receipt['roundtrip_storage_verified']
        assert receipt['original_rule']['sha256']==rule['sha256']
        assert receipt['original_executor_sha256']==file_sha(ROOT/'tests/atk/chunk_kda_fwd/executor_chunk_kda_fwd.py')
        assert file_sha(source)==receipt['actual_golden_file_sha256']
        if 'golden_context_sha256' in case:assert file_sha(source)==case['golden_context_sha256']
        ctx=torch.load(source,map_location='cpu',weights_only=False)
        h,t=case['heads'],case['tokens'];cu=case.get('cu')
        assert ctx['case']['heads']==h and ctx['case']['tokens']==t and ctx['case'].get('cu')==cu
        assert not ctx['spec']['initial_state'] and not ctx['spec']['output_final_state']
        expected=ctx['golden_output'];assert expected.dtype==torch.float64
        assert tensor_sha(expected)==receipt['tensor_storage_sha256']['golden_output']
        bank=Path(ctx['raw_input_bank']);assert file_sha(bank)==receipt['raw_input_bank_sha256']
        stored=torch.load(bank,map_location='cpu',weights_only=False);raw=stored['raw_inputs']
        names=('q','k','v','g','beta','alog','dt')
        raw_sha={n:tensor_sha(v) for n,v in zip(names,raw)}
        assert raw_sha==ctx['input_sha256']==receipt['input_sha256']==receipt['actual_NPU_input_sha256']
        device=[v.npu() for v in raw];assert {n:tensor_sha(v.cpu()) for n,v in zip(names,device)}==raw_sha
        kwargs=dict(layout='BSND',initial_state=None,output_final_state=False,cu_seqlens=cu,chunk_indices=None,
            safe_gate=True,lower_bound=-5.,use_gate_in_kernel=True,A_log=device[5],dt_bias=device[6],
            disable_recompute=False,return_intermediate_states=False,state_v_first=False,epsilon=1e-6,
            use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,allow_neg_eigval=False,use_exp2=True)
        calls=[];groups=[]
        def call(mode,label,requested=20):
            os.environ['KDA_C32_CORE_MODE']='frozen' if mode=='frozen20' else 'core'
            if requested is None:os.environ.pop('KDA_C32_ACTIVE_AIC',None)
            else:os.environ['KDA_C32_ACTIVE_AIC']=str(requested)
            os.environ['KDA_A3_C32_NATIVE']='1'
            chunk=64 if mode=='C64' else 32
            begin=time.monotonic();unix=time.time_ns();start=time.perf_counter_ns()
            result=chunk_kda_fwd(*device[:5],128**-.5,chunk,**kwargs);torch.npu.synchronize()
            elapsed=(time.perf_counter_ns()-start)/1000
            calls.append(dict(label=label,mode=mode,requested_aic_control=requested,requested_chunk=chunk,begin_monotonic=begin,end_monotonic=time.monotonic(),
                begin_unix_ns=unix,end_unix_ns=time.time_ns(),wall_us=elapsed))
            assert len(result)==12
            if mode!='C64':assert all(v is None for v in result[1:])
            return result[0],elapsed
        os.environ['KDA_C32_CORE_AUDIT']='1'
        frozen,_=call('frozen20','correctness-frozen');frozen=frozen.cpu()
        core,_=call('core20','correctness-core-default',requested=None);actual=core.cpu()
        repeat,_=call('core20','correctness-core-repeat');assert equal(actual,repeat.cpu())
        baseline,_=call('C64','correctness-C64');c64=baseline.cpu()
        os.environ.pop('KDA_C32_CORE_AUDIT',None)
        resource_rejections=[]
        if case.get('resource_rejections',False):
            for hint in ('24','21'):
                os.environ['KDA_C32_CORE_MODE']='core';os.environ['KDA_C32_ACTIVE_AIC']=hint
                began=time.monotonic();error=None
                try:
                    chunk_kda_fwd(*device[:5],128**-.5,32,**kwargs);torch.npu.synchronize()
                except Exception as exc:error=type(exc).__name__+': '+str(exc)
                assert error is not None,('unsupported plan was not rejected',hint)
                resource_rejections.append(dict(requested_aic=hint,error=error,begin_monotonic=began,end_monotonic=time.monotonic()))
            restored,_=call('core20','correctness-core-after-rejections');assert equal(actual,restored.cpu())
        assert equal(actual,frozen),'parameterized20 changed the frozen20 output bytes'
        assert equal(frozen,ctx['actual_output']),'rebuilt frozen20 differs from accepted S1 actual bytes'
        assert torch.isfinite(actual).all() and torch.isfinite(c64).all()
        whole=compare(actual,expected,'attention');heads=[];windows=[]
        for head in range(h):
            heads.append(dict(head=head,mixed=compare(actual[:,:,head].contiguous(),expected[:,:,head].contiguous(),f'head_{head}')))
        spans=list(zip(cu,cu[1:])) if cu is not None else [(0,t)]
        for seq,(start,end) in enumerate(spans):
            for head in range(h):
                for side,width in [(s,w) for w in (32,64,128,256) for s in ('first','last')]+[('tail',1),('tail',31)]:
                    left,right=(start,min(end,start+width)) if side=='first' else (max(start,end-width),end)
                    windows.append(dict(seq=seq,head=head,side=side,width=width,start=left,end=right,
                        mixed=compare(actual[:,left:right,head].contiguous(),expected[:,left:right,head].contiguous(),f'{seq}_{head}_{side}_{width}')))
        c64mixed=compare(c64,expected,'C64_attention')
        assert whole['result'] and all(x['mixed']['result'] for x in heads+windows) and c64mixed['result']
        negative=[]
        if h==4 and t==8192 and cu is None:
            wrong=actual.clone();wrong[:,:,0].zero_()
            negative=[compare(torch.zeros_like(actual),expected,'negative_zero'),compare(wrong,expected,'negative_head0')]
            assert all(not v['result'] for v in negative)
        if case.get('performance',True):
            for index,mode in enumerate(('C64','frozen20','core20','C64','core20','frozen20','C64','frozen20','core20')):
                for j in range(2):call(mode,f'group-{index}-warm-{j}')
                walls=[]
                for j in range(5):value,wall=call(mode,f'group-{index}-sample-{j}');walls.append(wall)
                assert equal(value.cpu(),c64 if mode=='C64' else actual)
                groups.append(dict(index=index,mode=mode,warmup=2,repeat=5,wall_us=walls))
        poison=[]
        if case.get('poison',True):
            os.environ['KDA_C32_CORE_MODE']='core'
            from public_core_canary import check
            before=len(calls);poison=check(torch,device,None,cu,actual,None,calls)
            for c in calls[before:]:c['mode']='core20'
        actual_input_after={n:tensor_sha(v.cpu()) for n,v in zip(names,device)}
        assert actual_input_after==raw_sha,'caller raw inputs were mutated'
        target=out/'actual-and-reused-original-golden.pt'
        payload=dict(case=case,raw_input_bank=str(bank),input_sha256=raw_sha,actual_output=actual,
            frozen_output=frozen,C64_output=c64,golden_output=expected)
        torch.save(payload,target);reread=torch.load(target,map_location='cpu',weights_only=False)
        storages={k:tensor_sha(payload[k]) for k in ('actual_output','frozen_output','C64_output','golden_output')}
        assert all(tensor_sha(reread[k])==v for k,v in storages.items())
        mapped={}
        for line in Path('/proc/self/maps').read_text().splitlines():
            path=line.split()[-1]
            if path.startswith('/') and any(v in path for v in ('fla_npu','libcust_','liboptiling','libopapi.so')) and Path(path).is_file():mapped[path]=file_sha(path)
        report=dict(case=case,precision_pass=True,whole=whole,heads=heads,seq_first_last_tail_windows=windows,
            output_nonfinite=0,C64_original_mixed=c64mixed,frozen20_core20_uint8_equal=True,S1_frozen20_uint8_equal=True,
            original_rule=rule,fresh_original_FP64=False,reused_original_FP64=True,
            resource_rejections=resource_rejections,
            original_golden_context=str(source),original_golden_context_sha256=file_sha(source),original_golden_receipt_sha256=file_sha(source.with_name('result.json')),
            input_sha256=raw_sha,actual_NPU_input_sha256=raw_sha,raw_input_bank=str(bank),raw_input_bank_sha256=file_sha(bank),
            actual_NPU_input_after_sha256=actual_input_after,
            actual_golden_file_sha256=file_sha(target),tensor_storage_sha256=storages,roundtrip_storage_verified=True,
            physical_chip=selector,package=str(fla_npu.__file__),mapped_libraries=mapped,public_poison_canary=poison,
            negative_controls=negative,calls=calls,groups=groups,torch=torch.__version__,torch_npu=torch_npu.__version__,
            python_executable=sys.executable,validator_sha256=file_sha(Path(__file__)),ATK=False)
        write(out/'result.json',report);completed.append(case['id'])
        print('CORE_CONTROL_COMPLETE',case['id'],len(heads),len(windows),flush=True)
        del repeat,baseline,core,frozen,actual,c64,expected,device,raw,ctx,stored,payload,reread,value
    time.sleep(3)
    write(a.output/'status.json',dict(status,stage='complete',completed=completed))
if __name__=='__main__':main()
