"""Timed public ACLNN CorePlan poison/canary; GetWorkspace and launch remain separate."""
import ctypes,time
from selected_contract import ROOT

def check(torch,raw,initial,cu,expected,expected_state,calls,*,strided=False):
    import sys
    sys.path.insert(0,str(ROOT/'tests/atk/common'))
    from aclnn_error_probe import RawApi,_CallContext
    api=RawApi();get=api.symbol('aclnnChunkKdaFwdV2GetWorkspaceSize');launch=api.symbol('aclnnChunkKdaFwdV2')
    launch.argtypes=[ctypes.c_void_p,ctypes.c_uint64,ctypes.c_void_p,ctypes.c_void_p];launch.restype=ctypes.c_int
    evidence=[]
    equal=lambda x,y:torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    for i,poison in enumerate((float('nan'),123.)):
        ctx=_CallContext(api);guard=256;step=2 if strided else 1
        host=torch.full((step*expected.numel()+2*guard,),-217.,dtype=expected.dtype)
        host[guard:-guard:step].fill_(poison);output_storage=host.npu()
        output=output_storage[guard:-guard:step].view(expected.shape)
        state_storage=state=None
        if expected_state is not None:
            host_state=torch.full((step*expected_state.numel()+2*guard,),-217.,dtype=expected_state.dtype)
            host_state[guard:-guard:step].fill_(poison);state_storage=host_state.npu()
            state=state_storage[guard:-guard:step].view(expected_state.shape)
        metadata=None
        if cu is not None:
            metadata=[v for seq,(start,end) in enumerate(zip(cu,cu[1:])) for chunk in range((end-start+31)//32) for v in (seq,chunk)]
        args=[ctx.tensor(v,'raw'+str(j),acl_format_override=2) for j,v in enumerate(raw)]
        args+=[ctx.tensor(initial,'initial',acl_format_override=2),ctx.int_array(cu),ctx.int_array(metadata),ctypes.c_char_p(b'BSND'),ctypes.c_double(128**-.5),ctypes.c_int64(32),ctypes.c_bool(True),ctypes.c_double(-5.),ctypes.c_bool(True),ctypes.c_bool(False),ctypes.c_double(1e-6),ctypes.c_bool(True),ctypes.c_bool(True),ctypes.c_bool(False),ctypes.c_bool(True),ctx.tensor(output,'attention',acl_format_override=2),ctx.tensor(state,'final',acl_format_override=2)]+[None]*14
        get.argtypes=[type(v) if isinstance(v,ctypes._SimpleCData) else ctypes.c_void_p for v in args]+[ctypes.POINTER(ctypes.c_uint64),ctypes.POINTER(ctypes.c_void_p)];get.restype=ctypes.c_int
        size=ctypes.c_uint64();executor=ctypes.c_void_p()
        begin=time.monotonic();unix=time.time_ns();timer=time.perf_counter_ns()
        try:
            get_started=time.perf_counter_ns();status=get(*args,ctypes.byref(size),ctypes.byref(executor));get_finished=time.perf_counter_ns();assert status==0,(status,api._recent_error_message())
            assert executor.value
            workspace_storage=torch.full((size.value+1024,),0xa5 if i==0 else 0x5a,dtype=torch.uint8).npu()
            workspace=workspace_storage[512:512+size.value]
            assert workspace.data_ptr()%512==0
            workspace_prepared=time.perf_counter_ns();stream=torch.npu.current_stream().npu_stream
            status=launch(workspace.data_ptr() if size.value else None,size.value,executor,stream);assert status==0,(status,api._recent_error_message())
            torch.npu.synchronize();launch_finished=time.perf_counter_ns()
            wall=(time.perf_counter_ns()-timer)/1000
            calls.append(dict(label='DUT-public-ACLNN-canary-'+str(i),requested_chunk=32,begin_monotonic=begin,end_monotonic=time.monotonic(),begin_unix_ns=unix,end_unix_ns=time.time_ns(),wall_us=wall))
            # Copy the owned contiguous storage, then inspect strided views on
            # CPU. This avoids an unrelated torch NPU contiguous-copy kernel
            # outside the recorded public call window.
            output_cpu=output_storage.cpu();actual=output_cpu[guard:-guard:step].view(expected.shape)
            assert equal(actual,expected),'public ACLNN poisoned output differs from its selected public control'
            assert torch.all(output_cpu[:guard]==-217.) and torch.all(output_cpu[-guard:]==-217.)
            if strided:assert torch.all(output_cpu[guard+1:-guard:step]==-217.)
            sentinel=0xa5 if i==0 else 0x5a
            workspace_cpu=workspace_storage.cpu()
            assert torch.all(workspace_cpu[:512]==sentinel) and torch.all(workspace_cpu[-512:]==sentinel)
            if state is not None:
                state_cpu=state_storage.cpu()
                assert equal(state_cpu[guard:-guard:step].view(expected_state.shape),expected_state)
                assert torch.all(state_cpu[:guard]==-217.) and torch.all(state_cpu[-guard:]==-217.)
                if strided:assert torch.all(state_cpu[guard+1:-guard:step]==-217.)
            evidence.append(dict(poison='NaN' if i==0 else 123.,workspace_poison=sentinel,workspace_bytes=size.value,GetWorkspaceSize_us=(get_finished-get_started)/1000,workspace_prepare_us=(workspace_prepared-get_finished)/1000,launch_and_sync_us=(launch_finished-workspace_prepared)/1000,output_guard_elements=guard,workspace_guard_bytes=512,strided_output_and_final=strided,all_guards_and_stride_holes_unchanged=True,attention_uint8_equal=True,final_uint8_equal=True if state is not None else None,public_API='aclnnChunkKdaFwdV2GetWorkspaceSize + aclnnChunkKdaFwdV2'))
        finally:ctx.destroy()
    return evidence
