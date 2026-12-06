#!/usr/bin/env python3
"""Supplemental real input views/device rejection/load proof; no performance claims."""
import argparse,ctypes,hashlib,json,os,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scripts/kda_c32_autonomous'))
from validate_public_native import tensor_sha,file_sha
from public_acl_checks import ExperimentalApi,_CallContext,arguments,workspace_get

def main():
    p=argparse.ArgumentParser();p.add_argument('--control',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--expected-package',type=Path,required=True);p.add_argument('--expected-experimental',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(exist_ok=False)
    chips=[int(x) for x in os.environ['ASCEND_RT_VISIBLE_DEVICES'].split(',')];assert chips==[14,15]
    def pids(chip):
        s=subprocess.check_output(['npu-smi','info','-t','proc-mem','-i',str(chip//2),'-c',str(chip%2)],text=True)
        return [int(v) for v in re.findall(r'Process id:\s*(\d+)',s)]
    guard=[]
    for i in range(11):
        seen={str(c):pids(c) for c in chips};guard.append(dict(monotonic=time.monotonic(),occupancy=seen))
        (a.output/'guard.json').write_text(json.dumps(guard,indent=2))
        assert not any(seen.values()),'occupied; no new context opened'
        if i<10:time.sleep(.5)
    # Reverse import order relative to the main migration control.
    import fla_npu
    assert Path(fla_npu.__file__).parent==a.expected_package
    from fla_npu.ops.ascendc import flash_kda_fwd_c32 as common,npu_flash_kda_fwd_c32 as alias
    import fla_npu_experimental as exp
    from fla_npu_experimental import flash_kda_fwd_c32
    assert Path(exp.__file__).parent==a.expected_experimental
    assert common is alias is flash_kda_fwd_c32
    import torch,torch_npu
    assert not torch.npu.is_initialized()
    torch.set_num_threads(1)
    for c in chips:assert not pids(c)
    torch.npu.set_device(0)
    acl=ctypes.CDLL('libascendcl.so');acl.aclrtSetOpExecuteTimeOutWithMs.argtypes=[ctypes.c_uint32]
    assert acl.aclrtSetOpExecuteTimeOutWithMs(30000)==0
    ctrl=json.loads((a.control/'result.json').read_text());payload=torch.load(a.control/'actual-and-reused-original-golden.pt',map_location='cpu',weights_only=False)
    assert ctrl['precision_pass'] and ctrl['case']['tokens']==33 and ctrl['case']['heads']==8
    bank=Path(ctrl['raw_input_bank']);assert file_sha(bank)==ctrl['raw_input_bank_sha256']
    raw=torch.load(bank,map_location='cpu',weights_only=False)['raw_inputs']
    names=('q','k','v','g','beta','alog','dt');raw_sha={n:tensor_sha(v) for n,v in zip(names,raw)}
    assert raw_sha==ctrl['input_sha256']
    parents=[];views=[];guards=[]
    for v in raw:
        count=512//v.element_size();host=torch.full((v.numel()+2*count,),-217.,dtype=v.dtype)
        host[count:-count].copy_(v.reshape(-1));base=host.npu();view=base[count:-count].view(v.shape)
        parents.append(base);views.append(view);guards.append(count)
    meta=lambda v:dict(shape=list(v.shape),strides=list(v.stride()),offset=v.storage_offset(),device=str(v.device),dtype=str(v.dtype),format=int(torch_npu.get_npu_format(v)))
    before=[meta(v) for v in views]
    host_before=[tensor_sha(v.cpu()) for v in parents]
    cu_base=torch.tensor([-777,0,33,-888],dtype=torch.int64);ci_base=torch.tensor([-777,0,0,0,1,-888],dtype=torch.int64)
    cu,ci=cu_base[1:-1],ci_base[1:-1]
    kw=dict(A_log=views[5],dt_bias=views[6],cu_seqlens=cu,chunk_indices=ci)
    result=flash_kda_fwd_c32(*views[:5],128**-.5,**kw);torch.npu.synchronize();actual=result[0].cpu()
    assert len(result)==12 and all(x is None for x in result[1:])
    equal=lambda x,y:torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    assert equal(actual,payload['actual_output']) and torch.isfinite(actual).all()
    assert before==[meta(v) for v in views]
    assert host_before==[tensor_sha(v.cpu()) for v in parents]
    assert torch.equal(cu_base,torch.tensor([-777,0,33,-888])) and torch.equal(ci_base,torch.tensor([-777,0,0,0,1,-888]))
    for c in chips:assert all(pid==os.getpid() for pid in pids(c))
    with torch.npu.device(1):other_dt=raw[6].npu()
    assert other_dt.device.index==1 and torch.npu.current_device()==0
    error=None
    try:flash_kda_fwd_c32(*views[:5],128**-.5,**dict(kw,dt_bias=other_dt))
    except (ValueError,RuntimeError) as exc:error=type(exc).__name__+': '+str(exc)
    assert error is not None,'Python accepted a different NPU device'
    api_path=next(a.expected_experimental.rglob('libcust_opapi.so'));api=ExperimentalApi(api_path);ctx=_CallContext(api)
    out=torch.empty_like(views[0]);cross=list(views);cross[6]=other_dt
    status,size,executor=workspace_get(api,arguments(ctx,cross,[0,33],out))
    assert status!=0 and size==0 and not executor.value
    C_wrong_device=dict(status=status,message=api._recent_error_message(),workspace=0,executor_null=True)
    good_args=arguments(ctx,views,[0,33],out)
    status,size,executor=workspace_get(api,good_args);assert status==0 and executor.value
    launch=api.symbol('aclnnFlashKdaFwdC32');launch.argtypes=[ctypes.c_void_p,ctypes.c_uint64,ctypes.c_void_p,ctypes.c_void_p];launch.restype=ctypes.c_int
    with torch.npu.device(1):wrong_ws=torch.empty((size,),dtype=torch.uint8,device='npu:1')
    bad_ws=launch(wrong_ws.data_ptr(),size,executor,torch.npu.current_stream().npu_stream);assert bad_ws!=0
    correct_ws=torch.empty((size,),dtype=torch.uint8,device='npu:0')
    status=launch(correct_ws.data_ptr(),size,executor,torch.npu.current_stream().npu_stream);assert status==0
    torch.npu.synchronize();direct=out.cpu();assert equal(direct,actual)
    assert host_before==[tensor_sha(v.cpu()) for v in parents]
    ctx.destroy()
    ref=ctrl['golden_reference'];source=Path(ref['container']);assert file_sha(source)==ref['file_sha256']
    golden=torch.load(source,map_location='cpu',weights_only=False)[ref['key']];assert tensor_sha(golden)==ref['tensor_storage_sha256']
    sys.path.insert(0,str(ROOT/'tests'));from kda_mixed_tolerance import comparator
    compare,rule=comparator(ROOT/'tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json');mixed=compare(actual,golden,'offset_view')
    assert mixed['result'] and rule['sha256']=='a817e2281cc4b541481ca9f943ff3d2359d71a2866072ae510e71631f37e3ab2'
    class DlInfo(ctypes.Structure):_fields_=[('file',ctypes.c_char_p),('base',ctypes.c_void_p),('symbol',ctypes.c_char_p),('address',ctypes.c_void_p)]
    dl=ctypes.CDLL('libdl.so.2');dl.dladdr.argtypes=[ctypes.c_void_p,ctypes.POINTER(DlInfo)];dl.dladdr.restype=ctypes.c_int
    owners={}
    libraries=[('experimental',api.libraries[0],'aclnnFlashKdaFwdC32GetWorkspaceSize'),('experimental',api.libraries[0],'aclnnFlashKdaFwdC32')]
    for lib in fla_npu.load_ascendc_opapi_libraries():
        if hasattr(lib,'aclnnChunkKdaFwdV2GetWorkspaceSize'):libraries.append(('formal',lib,'aclnnChunkKdaFwdV2GetWorkspaceSize'));break
    for kind,lib,name in libraries:
        info=DlInfo();assert dl.dladdr(ctypes.cast(getattr(lib,name),ctypes.c_void_p),ctypes.byref(info))
        path=Path(info.file.decode()).resolve();expected=a.expected_experimental if kind=='experimental' else a.expected_package
        assert path.is_relative_to(expected);owners[name]=dict(path=str(path),sha256=file_sha(path),kind=kind)
    torch.save(dict(actual_output=actual,direct_output=direct,raw_input_bank=str(bank),input_sha256=raw_sha,golden_reference=ref),a.output/'actual.pt')
    report=dict(pass_all=True,physical_chips=chips,PID=os.getpid(),starttick=Path('/proc/self/stat').read_text().split(') ')[1].split()[19],
        input_view_metadata=before,input_storage_byte_hash_before=host_before,input_storage_byte_hash_after=[tensor_sha(v.cpu()) for v in parents],
        inputs_and_metadata_unchanged=True,host_cu_ci_offset_views=True,actual_sha256=tensor_sha(actual),direct_sha256=tensor_sha(direct),
        original_mixed=mixed,original_rule=rule,original_FP64_reference=ref,Python_wrong_NPU_device_error=error,
        ACLNN_wrong_NPU_device=C_wrong_device,workspace_wrong_NPU_device_status=bad_ws,same_handle_valid_retry=True,
        reverse_import_order='formal before experimental',alias_identity=True,actual_symbol_providers=owners,
        torch=torch.__version__,torch_npu=torch_npu.__version__,performance_accepted=False,validator_sha256=file_sha(Path(__file__)))
    (a.output/'result.json').write_text(json.dumps(report,indent=2));print('OFFSET_DEVICE_LOAD_PROOF_COMPLETE',flush=True)
    for c in chips:assert all(pid==os.getpid() for pid in pids(c))

if __name__=='__main__':main()
