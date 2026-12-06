#!/usr/bin/env python3
"""Two idle A2 devices: continuous offset views and real cross-device rejections."""
import argparse,ctypes,json,os,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scripts/kda_c32_autonomous'))
from validate_public_native import tensor_sha,file_sha
from public_acl_checks import ExperimentalApi,_CallContext,arguments,workspace_get

def main():
    p=argparse.ArgumentParser()
    for name in ('control','input-bank','expected-experimental','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(exist_ok=False)
    chips=[int(x) for x in os.environ['ASCEND_RT_VISIBLE_DEVICES'].split(',')];assert len(chips)==2 and chips[0]!=chips[1]
    def pids(c):
        text=subprocess.check_output(['npu-smi','info','-t','proc-mem','-i',str(c),'-c','0'],text=True)
        return [int(x) for x in re.findall(r'Process id:\s*(\d+)',text)]
    guard=[]
    for i in range(11):
        seen={str(c):pids(c) for c in chips};guard.append(dict(time=time.monotonic(),pids=seen));(a.output/'guard.json').write_text(json.dumps(guard,indent=2))
        assert not any(seen.values()),'occupied; no context opened'
        if i<10:time.sleep(.5)
    import fla_npu_experimental as exp
    assert Path(exp.__file__).parent==a.expected_experimental
    from fla_npu_experimental import flash_kda_fwd_c32
    import torch,torch_npu
    assert not torch.npu.is_initialized() and not any(pids(c) for c in chips)
    torch.set_num_threads(1);torch.npu.set_device(0)
    acl=ctypes.CDLL('libascendcl.so');acl.aclrtSetOpExecuteTimeOutWithMs.argtypes=[ctypes.c_uint32];assert acl.aclrtSetOpExecuteTimeOutWithMs(30000)==0
    control=json.loads((a.control/'result.json').read_text());payload=torch.load(a.control/'actual.pt',map_location='cpu',weights_only=False)
    assert control['functional_pass'] and control['case']['tokens']==33 and control['case']['heads']==8
    assert file_sha(a.input_bank)==control['A2_bank']['A2_file_sha256']
    raw=torch.load(a.input_bank,map_location='cpu',weights_only=False)['raw_inputs'];names=('q','k','v','g','beta','alog','dt')
    sha={n:tensor_sha(v) for n,v in zip(names,raw)};assert sha==control['input_sha256']
    expected=payload['actual_output'];equal=lambda x,y:torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    parents=[];views=[]
    for v in raw:
        prefix=512//v.element_size();host=torch.full((v.numel()+2*prefix,),-217.,dtype=v.dtype);host[prefix:-prefix].copy_(v.reshape(-1));parent=host.npu();parents.append(parent);views.append(parent[prefix:-prefix].view(v.shape))
    before=[tensor_sha(v.cpu()) for v in parents]
    assert {n:tensor_sha(v.cpu()) for n,v in zip(names,views)}==sha
    metadata=[dict(shape=list(v.shape),stride=list(v.stride()),offset=v.storage_offset(),device=str(v.device)) for v in views]
    cu_parent=torch.tensor([-777,0,33,-888],dtype=torch.int64);ci_parent=torch.tensor([-777,0,0,0,1,-888],dtype=torch.int64)
    kw=dict(A_log=views[5],dt_bias=views[6],cu_seqlens=cu_parent[1:-1],chunk_indices=ci_parent[1:-1])
    result=flash_kda_fwd_c32(*views[:5],128**-.5,**kw);torch.npu.synchronize();actual=result[0].cpu();assert len(result)==12 and all(x is None for x in result[1:]) and equal(actual,expected)
    assert before==[tensor_sha(v.cpu()) for v in parents]
    for c in chips:assert all(x==os.getpid() for x in pids(c))
    with torch.npu.device(1):other_dt=raw[6].npu()
    assert other_dt.device.index==1 and torch.npu.current_device()==0
    error=None
    try:flash_kda_fwd_c32(*views[:5],128**-.5,**dict(kw,dt_bias=other_dt))
    except (ValueError,RuntimeError) as exc:error=str(exc)
    assert error is not None
    api_path=next(a.expected_experimental.rglob('libcust_opapi.so'));api=ExperimentalApi(api_path);ctx=_CallContext(api)
    out=torch.empty(expected.shape,dtype=expected.dtype,device='npu:0');cross=list(views);cross[6]=other_dt
    status,size,bad=workspace_get(api,arguments(ctx,cross,[0,33],out));assert status!=0 and size==0 and not bad.value
    wrong_input=dict(status=status,message=api._recent_error_message())
    status,size,prepared=workspace_get(api,arguments(ctx,views,[0,33],out));assert status==0 and prepared.value
    launch=api.symbol('aclnnFlashKdaFwdC32');launch.argtypes=[ctypes.c_void_p,ctypes.c_uint64,ctypes.c_void_p,ctypes.c_void_p];launch.restype=ctypes.c_int
    with torch.npu.device(1):wrong_ws=torch.empty((size,),dtype=torch.uint8,device='npu:1')
    bad_ws=launch(wrong_ws.data_ptr(),size,prepared,torch.npu.current_stream().npu_stream);assert bad_ws!=0
    ws=torch.empty((size,),dtype=torch.uint8,device='npu:0')
    with torch.npu.device(1):bad_current=launch(ws.data_ptr(),size,prepared,torch.npu.current_stream().npu_stream)
    assert bad_current!=0
    assert launch(ws.data_ptr(),size,prepared,torch.npu.current_stream().npu_stream)==0
    torch.npu.synchronize();direct=out.cpu();assert equal(direct,actual);ctx.destroy()
    assert metadata==[dict(shape=list(v.shape),stride=list(v.stride()),offset=v.storage_offset(),device=str(v.device)) for v in views]
    assert before==[tensor_sha(v.cpu()) for v in parents]
    assert torch.equal(cu_parent,torch.tensor([-777,0,33,-888])) and torch.equal(ci_parent,torch.tensor([-777,0,0,0,1,-888]))
    # Resolve actual symbol providers, separately from package inventory.
    class DlInfo(ctypes.Structure):_fields_=[('file',ctypes.c_char_p),('base',ctypes.c_void_p),('symbol',ctypes.c_char_p),('address',ctypes.c_void_p)]
    dl=ctypes.CDLL('libdl.so.2');dl.dladdr.argtypes=[ctypes.c_void_p,ctypes.POINTER(DlInfo)];dl.dladdr.restype=ctypes.c_int;providers={}
    for name in ('aclnnFlashKdaFwdC32GetWorkspaceSize','aclnnFlashKdaFwdC32'):
        info=DlInfo();assert dl.dladdr(ctypes.cast(api.symbol(name),ctypes.c_void_p),ctypes.byref(info));path=Path(info.file.decode()).resolve();assert path.is_relative_to(a.expected_experimental)
        providers[name]=dict(path=str(path),sha256=file_sha(path))
    case=dict(control['case'],id='h8-t33-dense-device-offset');bank=dict(control['A2_bank'],A2_bank=str(a.input_bank))
    target=a.output/'actual.pt';torch.save(dict(actual_output=actual,direct_output=direct,case=case,input_sha256=sha,original_FP64_reference=control['original_FP64_reference']),target)
    report=dict(case=case,functional_pass=True,precision_pending_original_CPU_review=True,performance_accepted=False,actual_file_sha256=file_sha(target),actual_sha256=tensor_sha(actual),output_nonfinite=0,input_sha256=sha,A2_bank=bank,original_FP64_reference=control['original_FP64_reference'],original_A3_actual=control['original_A3_actual'],input_and_metadata_unchanged=True,input_offset_metadata=metadata,parent_storage_SHA_before=before,parent_storage_SHA_after=[tensor_sha(v.cpu()) for v in parents],host_metadata_offset_and_sentinels_unchanged=True,Python_wrong_device=error,ACLNN_wrong_device=wrong_input,wrong_workspace_device_status=bad_ws,wrong_current_device_status=bad_current,same_handle_correct_retry=True,actual_symbol_providers=providers,physical_chips=chips,PID=os.getpid(),starttick=Path('/proc/self/stat').read_text().split(') ')[1].split()[19],torch=torch.__version__,torch_npu=torch_npu.__version__,validator_sha256=file_sha(Path(__file__)))
    (a.output/'result.json').write_text(json.dumps(report,indent=2));print('A2_TWO_DEVICE_OFFSET_COMPLETE',flush=True)
    for c in chips:assert all(x==os.getpid() for x in pids(c))
if __name__=='__main__':main()
