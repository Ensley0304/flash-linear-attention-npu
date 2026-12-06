#!/usr/bin/env python3
"""A2 functional gate through the normal experimental API; CPU golden is reviewed separately."""
import argparse,ctypes,json,os,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scripts/kda_c32_autonomous'))
from validate_public_native import tensor_sha,file_sha
from public_acl_checks import canary,negative_descriptors,negative_python

def main():
    p=argparse.ArgumentParser()
    for key in ('matrix','bank-proof','original-index','expected-experimental','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    physical=int(os.environ['ASCEND_RT_VISIBLE_DEVICES']);assert 0<=physical<8
    def pids():
        s=subprocess.check_output(['npu-smi','info','-t','proc-mem','-i',str(physical),'-c','0'],text=True)
        return [int(x) for x in re.findall(r'Process id:\s*(\d+)',s)]
    guard=[]
    for i in range(11):
        values=pids();guard.append(dict(time=time.monotonic(),pids=values));(a.output/'before-context-guard.json').write_text(json.dumps(guard))
        assert not values,'occupied before imports; no context opened'
        if i<10:time.sleep(.5)
    import fla_npu_experimental as exp
    assert Path(exp.__file__).parent==a.expected_experimental
    from fla_npu_experimental import flash_kda_fwd_c32
    import torch,torch_npu
    assert not torch.npu.is_initialized() and not pids()
    torch.set_num_threads(1);torch.npu.set_device(0)
    device_name=torch.npu.get_device_name(0);assert '910B' in device_name
    acl=ctypes.CDLL('libascendcl.so');acl.aclrtSetOpExecuteTimeOutWithMs.argtypes=[ctypes.c_uint32]
    assert acl.aclrtSetOpExecuteTimeOutWithMs(30000)==0
    matrix=json.loads(a.matrix.read_text());proof=json.loads(a.bank_proof.read_text());original=json.loads(a.original_index.read_text())
    banks={(x['heads'],x['tokens']):x for x in proof['banks']};refs={x['case']:x for x in original['cases']}
    api=next(a.expected_experimental.rglob('libcust_opapi.so'));completed=[]
    equal=lambda x,y:torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    for case in matrix:
        assert all(x==os.getpid() for x in pids()),'foreign occupancy before case'
        out=a.output/case['id'];out.mkdir();h,t=case['heads'],case['tokens'];info=banks[h,t];bank=Path(info['A2_bank'])
        assert file_sha(bank)==info['A2_file_sha256']
        raw=torch.load(bank,map_location='cpu',weights_only=False)['raw_inputs'];names=('q','k','v','g','beta','alog','dt')
        raw_sha={n:tensor_sha(v) for n,v in zip(names,raw)};assert raw_sha==info['input_sha256']
        parents=[]
        if t==1:
            device=[]
            for v in raw:
                prefix=512//v.element_size();host=torch.full((v.numel()+2*prefix,),-217.,dtype=v.dtype);host[prefix:-prefix].copy_(v.reshape(-1))
                parent=host.npu();parents.append(parent);device.append(parent[prefix:-prefix].view(v.shape))
        else:device=[v.npu() for v in raw]
        parent_sha=[tensor_sha(v.cpu()) for v in parents]
        assert {n:tensor_sha(v.cpu()) for n,v in zip(names,device)}==raw_sha
        metadata=[dict(shape=list(v.shape),stride=list(v.stride()),offset=v.storage_offset()) for v in device]
        cu=case.get('cu');bounds=cu or [0,t]
        canonical=[x for seq,(lo,hi) in enumerate(zip(bounds,bounds[1:])) for chunk in range((hi-lo+31)//32) for x in (seq,chunk)]
        kwargs=dict(A_log=device[5],dt_bias=device[6],cu_seqlens=cu)
        calls=[]
        def call(label,extra=None):
            begin=time.monotonic();unix=time.time_ns();start=time.perf_counter_ns()
            result=flash_kda_fwd_c32(*device[:5],128**-.5,**dict(kwargs,**(extra or {})));torch.npu.synchronize()
            calls.append(dict(label=label,mode='experimental',begin_monotonic=begin,end_monotonic=time.monotonic(),begin_unix_ns=unix,end_unix_ns=time.time_ns(),wall_us=(time.perf_counter_ns()-start)/1000))
            assert len(result)==12 and all(v is None for v in result[1:]);return result[0]
        first=call('normal-cold').cpu();assert torch.isfinite(first).all()
        os.environ['KDA_A3_C32_NATIVE']='0';os.environ['KDA_C32_ACTIVE_AIC']='24'
        repeat=call('normal-hot-legacy-env-ignored').cpu();assert equal(first,repeat)
        cpu_cu=torch.tensor([-777]+bounds+[-888],dtype=torch.int64)[1:-1]
        cpu_ci=torch.tensor([-777]+canonical+[-888],dtype=torch.int64)[1:-1]
        metadata_result=call('explicit-offset-host-metadata',dict(cu_seqlens=cpu_cu,chunk_indices=cpu_ci)).cpu();assert equal(first,metadata_result)
        rejections=negative_descriptors(torch,device,cu,api) if case.get('negative_descriptors') else []
        python_rejections=[]
        if case.get('negative_descriptors'):
            # Diagnostic-only creation of a real private-format tensor. Newer
            # torch_npu defaults otherwise replace this test allocation by ND.
            has_internal=hasattr(torch.npu.config,'allow_internal_format')
            old_internal=getattr(torch.npu.config,'allow_internal_format',None)
            try:
                if has_internal:torch.npu.config.allow_internal_format=True
                python_rejections=negative_python(torch,flash_kda_fwd_c32,device,cu)
            finally:
                if has_internal:torch.npu.config.allow_internal_format=old_internal
        poisoned=canary(torch,device,cu,first,calls,api) if case.get('poison',True) else []
        assert raw_sha=={n:tensor_sha(v.cpu()) for n,v in zip(names,device)}
        assert metadata==[dict(shape=list(v.shape),stride=list(v.stride()),offset=v.storage_offset()) for v in device]
        assert parent_sha==[tensor_sha(v.cpu()) for v in parents]
        original_ref=refs[case['id']]
        target=out/'actual.pt';torch.save(dict(actual_output=first,case=case,input_sha256=raw_sha,A2_input_bank=str(bank),original_A3_input_bank=info['original_bank'],original_FP64_reference=original_ref['original_FP64_reference']),target)
        stored=torch.load(target,map_location='cpu',weights_only=False);assert tensor_sha(stored['actual_output'])==tensor_sha(first)
        maps={}
        for line in Path('/proc/self/maps').read_text().splitlines():
            path=line.split()[-1]
            if path.startswith('/') and Path(path).is_file() and any(n in path for n in ('fla_npu_experimental','libascendcl','libnnopbase','libhccl')):maps[path]=file_sha(path)
        report=dict(case=case,functional_pass=True,precision_pending_original_CPU_review=True,performance_accepted=False,actual_file=str(target),actual_file_sha256=file_sha(target),actual_sha256=tensor_sha(first),output_nonfinite=0,input_sha256=raw_sha,A2_bank=info,input_and_metadata_unchanged=True,input_offset_metadata=metadata,parent_guard_sha256=parent_sha,original_FP64_reference=original_ref['original_FP64_reference'],original_A3_actual=original_ref['actual'],public_poison_canary=poisoned,ACLNN_negative_descriptors=rejections,Python_negative_requests=python_rejections,calls=calls,mapped_libraries=maps,device_name=device_name,physical_chip=physical,PID=os.getpid(),starttick=Path('/proc/self/stat').read_text().split(') ')[1].split()[19],python=sys.version,torch=torch.__version__,torch_npu=torch_npu.__version__,experimental_package=str(exp.__file__),validator_sha256=file_sha(Path(__file__)))
        (out/'result.json').write_text(json.dumps(report,indent=2));completed.append(case['id']);(a.output/'status.json').write_text(json.dumps(dict(stage='running',completed=completed)))
        print('A2_FUNCTIONAL_COMPLETE',case['id'],flush=True)
        del first,repeat,metadata_result,stored,device,parents,raw
    assert all(x==os.getpid() for x in pids())
    (a.output/'status.json').write_text(json.dumps(dict(stage='complete',completed=completed)))
if __name__=='__main__':main()
