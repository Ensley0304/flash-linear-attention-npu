#!/usr/bin/env python3
"""Private FULL short/long family diagnostic, not public performance acceptance.

Uses only frozen objects, unchanged actual raw inputs and saved original FP64
golden from the public stage. No new mathematical or scheduling candidate.
"""
import argparse,ctypes as ct,hashlib,json,os,re,subprocess,sys,time
from pathlib import Path
from selected_contract import ROOT
from validate_public_native import tensor_sha,file_sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('public-case','short-build','long-build','baseline-build','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    (a.output/'validator.py').write_bytes(Path(__file__).read_bytes())
    selector=int(os.environ['ASCEND_RT_VISIBLE_DEVICES']);assert selector not in (0,13)
    def busy():return bool(re.search(r'Process id:\s*\d+',subprocess.check_output(['npu-smi','info','-t','proc-mem','-i',str(selector//2),'-c',str(selector%2)],text=True)))
    assert not busy()
    import torch,torch_npu
    torch.set_num_threads(1)
    public=json.loads((a.public_case/'accuracy/result.json').read_text());case=public['case'];h,t=case['heads'],case['tokens'];cu=case['cu']
    assert public['precision_pass'] and t%32==0 and not case.get('initial') and not case.get('final')
    bank=Path(public['raw_input_bank']);assert file_sha(bank)==public['raw_input_bank_sha256']
    raw=torch.load(bank,map_location='cpu',weights_only=False)['raw_inputs']
    assert {k:tensor_sha(v) for k,v in zip(('q','k','v','g','beta','alog','dt'),raw)}==public['input_sha256']
    path=a.public_case/'accuracy/actual-and-original-golden.pt';assert file_sha(path)==public['actual_golden_file_sha256']
    golden=torch.load(path,map_location='cpu',weights_only=False)['golden_output']
    assert golden.dtype==torch.float64,'family diagnostic requires retained original FP64 golden'
    sys.path.insert(0,str(ROOT/'tests'));from kda_mixed_tolerance import comparator
    compare,rule=comparator(ROOT/'tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json');assert rule==public['original_rule']
    began=time.monotonic();clean=None
    while True:
        if busy():clean=None
        elif clean is None:clean=time.monotonic()
        elif time.monotonic()-clean>=3:break
        if time.monotonic()-began>600:raise RuntimeError('bounded idle wait')
        time.sleep(.5)
    torch.npu.set_device(0);assert torch.npu.get_device_name(0)=='Ascend910_9362'
    acl=ct.CDLL('libascendcl.so');acl.aclrtSetOpExecuteTimeOutWithMs.argtypes=[ct.c_uint32];assert acl.aclrtSetOpExecuteTimeOutWithMs(30000)==0
    receipt=json.loads((a.baseline_build/'selected-build.json').read_text());shim=a.baseline_build/receipt['shim']['file'];assert file_sha(shim)==receipt['shim']['sha256']
    lib=ct.CDLL(str(shim));lib.replay_load.argtypes=[ct.c_char_p,ct.c_char_p,ct.POINTER(ct.c_void_p),ct.POINTER(ct.c_void_p)]
    lib.replay_launch_sync.argtypes=[ct.c_void_p,ct.c_uint32,ct.c_void_p,ct.POINTER(ct.c_void_p)]
    sync=ct.c_void_p();acl.aclrtGetHardwareSyncAddr.argtypes=[ct.POINTER(ct.c_void_p)];assert acl.aclrtGetHardwareSyncAddr(ct.byref(sync))==0
    device=[v.npu() for v in raw];assert all(tensor_sha(x.cpu())==tensor_sha(y) for x,y in zip(device,raw))
    cuts=cu or [0,t];initial=torch.zeros((len(cuts)-1,h,128,128),dtype=torch.float32).npu()
    config=torch.tensor([h,t//32,0,0,0,len(cuts)-1],dtype=torch.uint64).view(torch.uint8).npu();cu_gpu=torch.tensor(cuts,dtype=torch.int64).npu()
    families={};calls=[]
    for label,build in (('short',a.short_build),('long',a.long_build)):
        manifest=build/'map-build.json';r=json.loads(manifest.read_text());assert r['native_resident']
        assert len(r['objects'])==1;item=r['objects'][0];obj=build/item['file'];assert file_sha(obj)==item['sha256']
        binary,fn=ct.c_void_p(),ct.c_void_p();assert lib.replay_load(str(obj).encode(),item['entry'].encode(),ct.byref(binary),ct.byref(fn))==0
        workspace=torch.full((r['workspace_bytes'],),0x5a,dtype=torch.uint8).npu();out=torch.full(raw[0].shape,float('nan'),dtype=torch.bfloat16).npu();final=torch.zeros(tuple(initial.shape),dtype=torch.float32).npu()
        keep=[*device,initial,workspace,out,final,config,cu_gpu];args=(ct.c_void_p*14)(*[v.data_ptr() for v in keep],sync.value)
        families[label]=dict(keep=keep,fn=fn,binary=binary,args=args,output=out,identity=dict(entry=item['entry'],object=str(obj),object_sha256=item['sha256'],receipt_sha256=file_sha(manifest),workspace_bytes=r['workspace_bytes'],export_state=False,initial=False))
    def call(label,phase):
        f=families[label];start=time.monotonic();unix=time.time_ns();timer=time.perf_counter_ns()
        status=lib.replay_launch_sync(f['fn'],20,torch.npu.current_stream().npu_stream,f['args']);assert status==0
        torch.npu.synchronize();wall=(time.perf_counter_ns()-timer)/1000
        calls.append(dict(family=label,label=phase,begin_monotonic=start,end_monotonic=time.monotonic(),begin_unix_ns=unix,end_unix_ns=time.time_ns(),wall_us=wall))
    checks={}
    for label in families:
        call(label,'correctness');value=families[label]['output'].cpu();assert torch.isfinite(value).all()
        whole=compare(value,golden,label);heads=[compare(value[:,:,i].contiguous(),golden[:,:,i].contiguous(),label+str(i)) for i in range(h)]
        windows=[]
        for seq,(start,end) in enumerate(zip(cuts,cuts[1:])):
            for head in range(h):
                for width in (1,31,32,64,128,256):
                    for left,right in ((start,min(end,start+width)),(max(start,end-width),end)):
                        windows.append(dict(seq=seq,head=head,start=left,end=right,mixed=compare(value[:,left:right,head].contiguous(),golden[:,left:right,head].contiguous(),label+str((seq,head,left,right)))))
        passed=bool(whole['result'] and all(v['result'] for v in heads) and all(v['mixed']['result'] for v in windows))
        torch.save(value,a.output/(label+'-actual.pt'));checks[label]=dict(whole=whole,heads=heads,windows=windows,pass_original_mixed=passed,output_sha256=tensor_sha(value))
    for group,label in enumerate(('short','long','short','long','short','long')):
        for j in range(2):call(label,f'group-{group}-warm-{j}')
        for j in range(5):call(label,f'group-{group}-sample-{j}')
    report=dict(scope=__doc__,case=case,physical_chip=selector,identities={k:v['identity'] for k,v in families.items()},calls=calls,precision=checks,
        original_rule=rule,public_case=str(a.public_case),public_result_sha256=file_sha(a.public_case/'accuracy/result.json'),golden_file_sha256=file_sha(path),golden_dtype=str(golden.dtype),input_sha256=public['input_sha256'],all_actual_input_copyback_equal=True,shim=str(shim),shim_sha256=file_sha(shim),export_state=False,new_kernel=False)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print('SHORT_LONG_FULL_DIAGNOSTIC',case['id'],json.dumps({k:v['pass_original_mixed'] for k,v in checks.items()}),flush=True)

if __name__=='__main__':main()
