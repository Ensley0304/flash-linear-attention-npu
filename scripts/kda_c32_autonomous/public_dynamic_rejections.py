"""Illegal requests through the normal Python/Stable API; no accepted fallback."""
def check(chunk_kda_fwd,torch,raw,kwargs):
    tests=[('epsilon',dict(epsilon=1e-4)),('qk_norm_off',dict(use_qk_l2norm_in_kernel=False)),
           ('beta_sigmoid_off',dict(use_beta_sigmoid_in_kernel=False)),('exp2_off',dict(use_exp2=False)),
           ('negative_eigenvalue',dict(allow_neg_eigval=True)),
           ('cu_decreasing',dict(cu_seqlens=[0,raw[0].shape[1]+1,raw[0].shape[1]])),
           ('noncanonical_chunk_indices',dict(cu_seqlens=[0,raw[0].shape[1]],chunk_indices=[0,1]))]
    result=[]
    for name,patch in tests:
        args=dict(kwargs);args.update(patch)
        try:chunk_kda_fwd(*raw[:5],128**-.5,32,**args)
        except (RuntimeError,ValueError) as error:result.append(dict(test=name,rejected=True,error_type=type(error).__name__,message=str(error)))
        else:raise AssertionError('illegal request accepted: '+name)
    empty=[v[:,:0] if i<5 else v for i,v in enumerate(raw)]
    empty_options=dict(kwargs,cu_seqlens=[0,1],chunk_indices=None)
    try:chunk_kda_fwd(*empty[:5],128**-.5,32,**empty_options)
    except (RuntimeError,ValueError) as error:result.append(dict(test='zero_T_nonzero_cu',rejected=True,error_type=type(error).__name__,message=str(error)))
    else:raise AssertionError('zero T with cu ending at1 accepted')
    torch.npu.synchronize()
    return result
