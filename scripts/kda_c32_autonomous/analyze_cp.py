#!/usr/bin/env python3
"""PR1493-style two-summary feasibility with actual NPU factors, CPU only."""
import argparse
import json
import sys
from pathlib import Path
from selected_contract import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--context",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--segments",type=int,default=6)
    p.add_argument("--f-only",action="store_true",help="diagnose exact-zero F absorption cost; no precision claim")
    a=p.parse_args()
    import torch
    torch.set_num_threads(1)
    d=torch.load(a.context,map_location="cpu",weights_only=False)
    case=d["case"];h,t=case["heads"],case["tokens"];n=t//32
    q,k,v,g,beta,alog,dt,initial=d["inputs"]
    factors=d["factors"].reshape(n,h,-1)
    bf=lambda x:x.bfloat16().float()
    def matrix(j,offset,r,c):
        return factors[j,:,offset:offset+r*c*2].contiguous().view(torch.bfloat16).reshape(h,r,c).float()
    fs=[]
    for j in range(n):
        meta=factors[j,:,28672:29312].contiguous().view(torch.float32).reshape(h,160)
        fs.append((matrix(j,0,32,128),matrix(j,8192,32,128),matrix(j,16384,32,128),
            matrix(j,24576,32,32),matrix(j,26624,32,32),meta[:,:32,None],meta[:,32:,None],
            v[0,j*32:(j+1)*32].permute(1,0,2).float()))
    def step(j,state,zero=False,output=True):
        qp,kp,kr,m,aa,weight,gamma,vv=fs[j]
        projected=bf(state);dd=kp@projected
        if case["config"].split("_")[0].startswith("d"):dd=bf(dd)
        yy=bf(m@bf(weight*((torch.zeros_like(vv) if zero else vv)-dd)))
        delta=kr.transpose(1,2)@yy
        if "l" in case["config"].split("_")[0]:delta=bf(delta)
        return bf(gamma*projected+delta),bf(qp@projected+aa@yy).permute(1,0,2) if output else None
    start=bf(initial.reshape(h,128,128)) if d.get("has_initial") else torch.zeros(h,128,128)
    if a.f_only:
        rows=[];bounds=[n*s//a.segments for s in range(a.segments+1)]
        for s in range(1,a.segments-1):
            ff=torch.eye(128).expand(h,-1,-1).clone();first_zero=[None]*h
            for j in range(bounds[s],bounds[s+1]):
                ff,_=step(j,ff,True,False)
                for head in range(h):
                    if first_zero[head] is None and (ff[head]==0).all():first_zero[head]=j-bounds[s]+1
                if all(x is not None for x in first_zero):break
            rows.append(dict(segment=s,count=bounds[s+1]-bounds[s],first_exact_zero=first_zero,
                final_max_abs=ff.abs().amax(dim=(1,2)).tolist()))
        report=dict(scope="CPU real-factor F absorption only; no precision/performance acceptance",case=case,rows=rows)
        a.output.write_text(json.dumps(report,indent=2)+"\n");print(json.dumps(report),flush=True)
        return
    states=[start];seq=[]
    for j in range(n):
        state,out=step(j,states[-1]);states.append(state);seq.append(out)
    bounds=[n*s//a.segments for s in range(a.segments+1)]
    summaries=[]
    for s in range(1,a.segments-1):
        ff=torch.eye(128).expand(h,-1,-1).clone();gg=torch.zeros_like(start)
        for j in range(bounds[s],bounds[s+1]):
            ff,_=step(j,ff,True,False);gg,_=step(j,gg,False,False)
        summaries.append((ff,gg))
    seeds=[start,states[bounds[1]]];errors=[]
    def metrics(x,y):
        err=(x.double()-y.double())
        return dict(nrmse=float(err.square().mean().sqrt()/y.double().square().mean().sqrt().clamp_min(1e-30)),
            max_abs=float(err.abs().max()))
    for s,(ff,gg) in enumerate(summaries,1):seeds.append(bf(ff@seeds[s]+gg))
    replay=[]
    for s in range(a.segments):
        state=seeds[s];errors.append(dict(segment=s,seed=metrics(state,states[bounds[s]])))
        for j in range(bounds[s],bounds[s+1]):
            state,out=step(j,state);replay.append(out)
    sys.path[:0]=[str(ROOT/"tests/atk/chunk_kda_fwd"),str(ROOT/"tests")]
    from executor_chunk_kda_fwd import _PreparedInputs,_reference_impl
    from kda_mixed_tolerance import comparator
    prepared=_PreparedInputs(q=q.double(),k=k.double(),v=v.double(),g=g.double(),beta=beta.double(),
        A_log=alog.double(),dt_bias=dt.double(),initial_state=initial.double() if d.get("has_initial") else None,
        cu_seqlens=None,chunk_indices=None,seed=20261201)
    spec=dict(layout="BSND",T=t,HV=h,K=128,chunk_size=32,scale=128**-.5,safe_gate=True,lower_bound=-5.,
        use_gate_in_kernel=True,use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,epsilon=1e-6,
        output_final_state=True,disable_recompute=False,return_intermediate_states=False,state_v_first=False)
    expected=_reference_impl(prepared,spec)[0]
    compare,rule=comparator(ROOT/"tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json")
    out=torch.cat(replay).unsqueeze(0).bfloat16();base=torch.cat(seq).unsqueeze(0).bfloat16()
    report=dict(scope="CPU actual-factor feasibility only; not NPU precision/performance",case=case,
        model_case=not d.get("weak",False),weak_gate_stress=d.get("weak",False),
        segments=a.segments,bounds=bounds,seed_errors=errors,baseline_to_npu=metrics(base,d["baseline_output"]),
        summary_f=[dict(segment=s+1,max_abs_per_head=ff.abs().amax(dim=(1,2)).tolist(),
            nonzero_per_head=(ff!=0).sum(dim=(1,2)).tolist()) for s,(ff,gg) in enumerate(summaries)],
        replay_to_baseline=metrics(out,base),replay_to_fp64=metrics(out,expected),
        mixed=compare(out,expected,"attn_out"),rule=rule)
    a.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":main()
