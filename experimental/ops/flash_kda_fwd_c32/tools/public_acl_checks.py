"""Explicit new ACLNN poison/guards and negative descriptors, outside normal timing."""
import ctypes,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'tests/atk/common'))
from aclnn_error_probe import RawApi,_CallContext

class ExperimentalApi(RawApi):
    def __init__(self,path):self.libraries=[ctypes.CDLL(str(path),mode=ctypes.RTLD_LOCAL)]

def arguments(ctx,raw,cu,output,*,indices=None):
    values=[ctx.tensor(v,'raw'+str(i),acl_format_override=2) for i,v in enumerate(raw)]
    values+=[None,ctx.int_array(cu),ctx.int_array(indices),ctypes.c_char_p(b'BSND'),ctypes.c_double(128**-.5),
        ctypes.c_bool(True),ctypes.c_double(-5),ctypes.c_bool(True),ctypes.c_bool(False),ctypes.c_double(1e-6),
        ctypes.c_bool(True),ctypes.c_bool(True),ctypes.c_bool(False),ctypes.c_bool(True),
        ctx.tensor(output,'attention',acl_format_override=2)]+[None]*15
    assert len(values)==37
    return values

def workspace_get(api,args):
    get=api.symbol('aclnnFlashKdaFwdC32GetWorkspaceSize')
    get.argtypes=[type(v) if isinstance(v,ctypes._SimpleCData) else ctypes.c_void_p for v in args]+[
        ctypes.POINTER(ctypes.c_uint64),ctypes.POINTER(ctypes.c_void_p)]
    get.restype=ctypes.c_int
    size=ctypes.c_uint64(777);executor=ctypes.c_void_p(777)
    status=get(*args,ctypes.byref(size),ctypes.byref(executor))
    return status,size.value,executor

def canary(torch,raw,cu,expected,calls,api_path):
    api=ExperimentalApi(api_path);launch=api.symbol('aclnnFlashKdaFwdC32')
    launch.argtypes=[ctypes.c_void_p,ctypes.c_uint64,ctypes.c_void_p,ctypes.c_void_p];launch.restype=ctypes.c_int
    evidence=[]
    equal=lambda x,y:torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    for i,poison in enumerate((float('nan'),123.)):
        ctx=_CallContext(api);guard=256
        host=torch.full((expected.numel()+guard*2,),-217.,dtype=expected.dtype);host[guard:-guard].fill_(poison)
        storage=host.npu();output=storage[guard:-guard].view(expected.shape)
        indices=None if cu is None else [x for seq,(a,b) in enumerate(zip(cu,cu[1:])) for chunk in range((b-a+31)//32) for x in (seq,chunk)]
        args=arguments(ctx,raw,cu,output,indices=indices)
        begin=time.monotonic();unix=time.time_ns();timer=time.perf_counter_ns()
        try:
            status,size,executor=workspace_get(api,args);get_end=time.perf_counter_ns()
            assert status==0 and executor.value,(status,api._recent_error_message())
            sentinel=0xa5 if i==0 else 0x5a
            ws_storage=torch.full((size+1024,),sentinel,dtype=torch.uint8).npu();ws=ws_storage[512:512+size]
            assert ws.data_ptr()%512==0
            bad_null=launch(None,size,executor,torch.npu.current_stream().npu_stream)
            bad_small=launch(ws.data_ptr(),size-1,executor,torch.npu.current_stream().npu_stream)
            bad_input_alias=launch(raw[0].data_ptr(),size,executor,torch.npu.current_stream().npu_stream)
            bad_output_alias=launch(output.data_ptr(),size,executor,torch.npu.current_stream().npu_stream)
            bad_executor=launch(None,0,None,torch.npu.current_stream().npu_stream)
            assert all(status!=0 for status in (bad_null,bad_small,bad_input_alias,bad_output_alias,bad_executor))
            prepared=time.perf_counter_ns()
            status=launch(ws.data_ptr(),size,executor,torch.npu.current_stream().npu_stream)
            assert status==0,(status,api._recent_error_message())
            torch.npu.synchronize();end=time.perf_counter_ns()
            calls.append(dict(label='experimental-ACLNN-canary-'+str(i),mode='experimental',
                begin_monotonic=begin,end_monotonic=time.monotonic(),begin_unix_ns=unix,end_unix_ns=time.time_ns(),wall_us=(end-timer)/1000))
            actual=storage.cpu();ws_cpu=ws_storage.cpu()
            assert equal(actual[guard:-guard].view(expected.shape),expected)
            assert torch.all(actual[:guard]==-217.) and torch.all(actual[-guard:]==-217.)
            assert torch.all(ws_cpu[:512]==sentinel) and torch.all(ws_cpu[-512:]==sentinel)
            evidence.append(dict(poison='NaN' if i==0 else 123.,workspace_bytes=size,GetWorkspaceSize_us=(get_end-timer)/1000,
                workspace_prepare_us=(prepared-get_end)/1000,launch_and_sync_us=(end-prepared)/1000,
                output_guard_elements=guard,workspace_guard_bytes=512,workspace_null_status=bad_null,workspace_undersized_status=bad_small,null_executor_status=bad_executor,workspace_input_alias_status=bad_input_alias,workspace_output_alias_status=bad_output_alias,validation_errors_retry_same_handle=True,all_guards_unchanged=True,attention_uint8_equal=True,
                public_API='aclnnFlashKdaFwdC32GetWorkspaceSize + aclnnFlashKdaFwdC32'))
        finally:ctx.destroy()
    return evidence

def negative_descriptors(torch,raw,cu,api_path):
    api=ExperimentalApi(api_path);ctx=_CallContext(api);output=torch.empty_like(raw[0])
    base=arguments(ctx,raw,cu,output);records=[]
    def reject(name,args):
        before=time.monotonic();status,size,executor=workspace_get(api,args);message=api._recent_error_message()
        assert status!=0 and size==0 and not executor.value,(name,status,size,executor.value,message)
        records.append(dict(name=name,status=status,message=message,workspace_bytes=size,executor_null=True,
            begin_monotonic=before,end_monotonic=time.monotonic(),kernel_launched=False))
    def change(name,index,value):
        args=list(base);args[index]=value;reject(name,args)
    try:
        for i,name in enumerate(('q','k','v','g','beta','A_log','dt_bias')):change('missing-'+name,i,None)
        change('missing-attn-out',21,None)
        for name,index,value in [('layout',10,ctypes.c_char_p(b'TND')),('scale-nan',11,ctypes.c_double(float('nan'))),
            ('scale-inf',11,ctypes.c_double(float('inf'))),('lower',13,ctypes.c_double(-4)),('epsilon',16,ctypes.c_double(1e-5))]:change(name,index,value)
        for name,index,value in [('safe',12,False),('gate',14,False),('state-v-first',15,True),('norm',17,False),('beta',18,False),('negative',19,True),('exp2',20,False)]:change(name,index,ctypes.c_bool(value))
        change('initial-state',7,base[3])
        for index in range(22,37):change('unsupported-output-'+str(index),index,base[21])
        for name,values in [('empty-cu',[]),('wrong-end',[0,raw[0].shape[1]-1]),('two-segments',[0,1,raw[0].shape[1]]),('empty-span',[0,0,1,raw[0].shape[1]])]:change(name,8,ctx.int_array(values))
        change('bad-indices',9,ctx.int_array([0,1]))
        for name,index,value in [('H3-q',0,raw[0][:,:,:3]),('T0-q',0,raw[0][:,:0]),('B2-q',0,raw[0][:,:1].expand(2,1,-1,-1)),('T-over-limit-q',0,raw[0][:,:1].expand(1,131073,-1,-1)),('grouped-k-heads',1,raw[1][:,:,:3]),('beta-rank2',4,raw[4].view(raw[4].shape[1:]))]:
            change(name,index,ctx.tensor(value,name,acl_format_override=2))
        change('g-dtype',3,ctx.tensor(raw[3].cpu().to(torch.bfloat16).npu(),'wrong-g',acl_format_override=2))
        change('wrong-device-CPU-q',0,ctx.tensor(raw[0].cpu(),'cpu-q',acl_format_override=2))
        change('output-input-alias',21,base[0])
        shape=list(raw[0].shape);shape[-1]*=2
        strided=torch.empty(shape,dtype=raw[0].dtype,device=raw[0].device)[...,::2]
        change('noncontiguous-q',0,ctx.tensor(strided,'strided-q',acl_format_override=2))
        change('noncontiguous-output',21,ctx.tensor(strided,'strided-o',acl_format_override=2))
        change('non-ND-q',0,ctx.tensor(raw[0],'non-ND-q',acl_format_override=29))
        change('undersized-storage-output',21,ctx.tensor(output,'small-storage',acl_format_override=2,storage_shape_override=(1,)))
        return records
    finally:ctx.destroy()


def negative_python(torch,operator,raw,cu):
    base=dict(A_log=raw[5],dt_bias=raw[6],cu_seqlens=cu)
    records=[]
    def reject(name,args=None,kw=None,scale=128**-.5):
        before=time.monotonic();error=None
        try:operator(*(raw[:5] if args is None else args),scale,**(base if kw is None else kw))
        except (TypeError,ValueError,RuntimeError) as exc:error=type(exc).__name__+': '+str(exc)
        assert error is not None,('Python accepted unsupported request',name)
        records.append(dict(name=name,error=error,begin_monotonic=before,end_monotonic=time.monotonic(),expected_no_kernel=True))
    def change(name,**values):reject(name,kw=dict(base,**values))
    for name,value in [('chunk_size',32),('chunkSize',32),('requested_aic',24),('layout','TND'),
        ('A_log',None),('dt_bias',None),('epsilon',float('nan')),('epsilon',float('inf')),
        ('lower_bound',-4.),('initial_state',raw[3]),('output_final_state',True),('disable_recompute',True),
        ('return_intermediate_states',True),('safe_gate',False),('safe_gate',1),('use_gate_in_kernel',False),
        ('state_v_first',True),('use_qk_l2norm_in_kernel',False),('use_beta_sigmoid_in_kernel',False),
        ('allow_neg_eigval',True),('use_exp2',False)]:change(name,**{name:value})
    for name,value in [('scale-nan',float('nan')),('scale-inf',float('inf')),('scale-wrong',1.)]:reject(name,scale=value)
    for name in ('q_hat_out','k_hat_out','q_rstd_out','k_rstd_out','beta_eff_out'):change(name,**{name:raw[0]})
    for name,values in [('empty-cu',[]),('wrong-end',[0,raw[0].shape[1]-1]),('unsupported-two-segments',[0,1,raw[0].shape[1]]),
        ('bool-cu',[False,raw[0].shape[1]]),('overflow-cu',[0,2**63]),('float-cu',[0.,float(raw[0].shape[1])])]:change(name,cu_seqlens=values)
    change('ci-without-cu',cu_seqlens=None,chunk_indices=[])
    change('bad-ci',cu_seqlens=[0,raw[0].shape[1]],chunk_indices=[0,1])
    change('CPU-cu-wrong-dtype',cu_seqlens=torch.tensor([0,raw[0].shape[1]],dtype=torch.int32))
    change('NPU-cu',cu_seqlens=torch.tensor([0,raw[0].shape[1]],dtype=torch.int64).npu())
    for name,index,value in [('CPU-q',0,raw[0].cpu()),('wrong-g-dtype',3,raw[3].cpu().to(torch.bfloat16).npu()),
        ('unsupported-H3',0,raw[0][:,:,:3]),('empty-T',0,raw[0][:,:0]),('grouped-k-heads',1,raw[1][:,:,:3]),
        ('requires-grad',3,raw[3].detach().requires_grad_(True))]:
        args=list(raw[:5]);args[index]=value;reject(name,args=args)
    shape=list(raw[0].shape);shape[-1]*=2
    args=list(raw[:5]);args[0]=torch.empty(shape,dtype=raw[0].dtype,device=raw[0].device)[...,::2]
    reject('noncontiguous-q',args=args)
    import torch_npu
    empty_format=getattr(torch_npu,'empty_with_format',None)
    if empty_format is not None:
        args=list(raw[:5]);args[0]=empty_format(tuple(raw[0].shape),dtype=raw[0].dtype,device=raw[0].device,acl_format=29)
        assert int(torch_npu.get_npu_format(args[0]))==29
        reject('non-ND-q',args=args)
    else:
        records.append(dict(name='non-ND-q',tested=False,reason='empty_with_format unavailable; direct ACLNN descriptor format negative remains separate'))
    return records
