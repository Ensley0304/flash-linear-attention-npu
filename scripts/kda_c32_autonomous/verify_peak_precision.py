#!/usr/bin/env python3
"""CPU-only verification of actual FULL captures with original FP64/case508 mixed.

This is the developer's self-check, not independent coordinator acceptance.
Inputs and actual tensors come from the unchanged capture path of the validator.
"""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
from selected_contract import ROOT

def tensor_sha(t):
    b=memoryview(t.contiguous().view(__import__('torch').uint8).numpy()).cast('B')
    h=hashlib.sha256()
    for at in range(0,len(b),1<<20):h.update(b[at:at+(1<<20)])
    return h.hexdigest()

def file_sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('use a fresh verification directory')
    a.output.mkdir(parents=True);sys.dont_write_bytecode=True
    sys.path[:0]=[str(ROOT/'tests/atk/chunk_kda_fwd'),str(ROOT/'tests')]
    import torch
    from executor_chunk_kda_fwd import _PreparedInputs,_reference_impl
    from kda_mixed_tolerance import comparator
    torch.set_num_threads(1);started=time.monotonic()
    c=torch.load(a.context,map_location='cpu',weights_only=False)
    case=c['case'];assert c['model_case'] and not c['weak'] and c['diagnostic_tokens'] is None
    q,k,v,g,beta,alog,dt,initial=c['inputs'];actual=c['candidate_output'];state=c['candidate_state']
    h,t=case['heads'],case['tokens'];assert q.shape==actual.shape==(1,t,h,128)
    assert q.dtype==k.dtype==v.dtype==actual.dtype==torch.bfloat16
    assert g.dtype==beta.dtype==alog.dtype==dt.dtype==torch.float32
    cu=[0,t//8,3*t//8,t] if case['varlen'] else None;assert c.get('cu_seqlens')==cu
    assert torch.isfinite(actual).all() and torch.isfinite(state).all()
    input_sha={name:tensor_sha(z) for name,z in zip(('q','k','v','g','beta','alog','dt','initial'),c['inputs'])}
    prepared=_PreparedInputs(q=q.double(),k=k.double(),v=v.double(),g=g.double(),beta=beta.double(),
        A_log=alog.double(),dt_bias=dt.double(),initial_state=None,cu_seqlens=cu,chunk_indices=None,seed=20261201)
    spec=dict(layout='BSND',T=t,HV=h,K=128,chunk_size=32,scale=128**-.5,safe_gate=True,lower_bound=-5.,
        use_gate_in_kernel=True,use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,epsilon=1e-6,
        output_final_state=True,disable_recompute=False,return_intermediate_states=False,state_v_first=False)
    golden=_reference_impl(prepared,spec);assert golden[0].dtype==torch.float64
    compare,rule=comparator(ROOT/'tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json')
    assert rule['sha256']=='a817e2281cc4b541481ca9f943ff3d2359d71a2866072ae510e71631f37e3ab2'
    assert rule['type']=='high_precision' and rule['small_value']==1.0 and rule['source_case_id']==508
    assert rule['error_threshold']=={'torch.bfloat16':0.00396728515625,'torch.float32':6.103515625e-05}
    assert rule['error_balance_threshold']=={'torch.bfloat16':0.0078125,'torch.float32':6.103515625e-05}
    whole=compare(actual,golden[0],'attn_out');aux=compare(state,golden[1],'final_state_auxiliary')
    heads=[dict(head=head,original_mixed=compare(actual[:,:,head].contiguous(),golden[0][:,:,head].contiguous(),'head_'+str(head))) for head in range(h)]
    spans=list(zip(cu,cu[1:])) if cu else [(0,t)];windows=[]
    for seq,(start,end) in enumerate(spans):
        for head in range(h):
            for chunks in (1,2,4,8):
                finish=min(end,start+chunks*32)
                windows.append(dict(sequence=seq,head=head,chunks=chunks,start=start,end=finish,
                    original_mixed=compare(actual[:,start:finish,head].contiguous(),golden[0][:,start:finish,head].contiguous(),f'boundary_{seq}_{head}_{chunks}')))
    negative=[]
    if case['id']=='h4-t16384-dense':
        negative.append(dict(kind='all_zero',result=compare(torch.zeros_like(actual),golden[0],'negative_zero')))
        wrong=actual.clone();wrong[:,:,0].zero_()
        negative.append(dict(kind='missing_head0',result=compare(wrong,golden[0],'negative_missing_head0')))
        assert all(not x['result']['result'] for x in negative)
    published=(golden[0].float(),golden[1].float())
    tensors=dict(actual_output=actual,actual_state=state,golden_output=published[0],golden_state=published[1],input_sha256=input_sha,spec=spec)
    target=a.output/'actual-and-original-golden.pt';torch.save(tensors,target)
    reread=torch.load(target,map_location='cpu',weights_only=False)
    storage_sha={key:tensor_sha(tensors[key]) for key in ('actual_output','actual_state','golden_output','golden_state')}
    assert all(tensor_sha(reread[k])==v for k,v in storage_sha.items())
    err=actual.double()-golden[0]
    report=dict(scope='developer CPU self-verification; actual saved NPU inputs/outputs, original FP64 and original case508 mixed; not ATK or independent review',
        case=case['id'],passed=whole['result'] and all(x['original_mixed']['result'] for x in heads+windows),
        original_mixed=whole,auxiliary_FP32_state_strict=aux,input_sha256=input_sha,
        tensor_storage_sha256=storage_sha,roundtrip_storage_verified=True,context_sha256=file_sha(a.context),
        actual_and_golden_file_sha256=file_sha(target),original_rule=rule,spec=spec,
        output_NRMSE=float(err.square().mean().sqrt()/golden[0].square().mean().sqrt()),output_max_abs=float(err.abs().max()),
        output_nonfinite=int((~torch.isfinite(actual)).sum()),state_nonfinite=int((~torch.isfinite(state)).sum()),
        heads=heads,boundary_windows=windows,negative_controls=negative,fresh_original_FP64=True,
        published_golden_policy='original FP64 reference -> FP32, unchanged comparator policy',
        CPU_wall_seconds=time.monotonic()-started,original_executor_sha256=file_sha(ROOT/'tests/atk/chunk_kda_fwd/executor_chunk_kda_fwd.py'),
        verifier_sha256=file_sha(Path(__file__)),PID=os.getpid(),starttick=Path('/proc/self/stat').read_text().split(') ')[1].split()[19])
    (a.output/'original-CPU.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('case','passed','output_NRMSE','output_nonfinite','state_nonfinite','CPU_wall_seconds')}),flush=True)
    assert report['passed']

if __name__=='__main__':main()
