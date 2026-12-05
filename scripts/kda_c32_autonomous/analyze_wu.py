#!/usr/bin/env python3
"""CPU numeric feasibility using real NPU factors. No performance claim."""
import argparse
import json
import sys
from pathlib import Path
from selected_contract import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--context",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    import torch
    torch.set_num_threads(1)
    d=torch.load(a.context,map_location="cpu",weights_only=False)
    if isinstance(d["inputs"],dict):
        old=d["inputs"]
        d["case"]=dict(id=f"b0-h{old['heads']}-t{old['chunks']*32}",heads=old["heads"],tokens=old["chunks"]*32,config="dgl_ab_on")
        d["inputs"]=[old[x] for x in ("q","k","v","g","beta","alog","dt","initial")]
        d["baseline_output"]=d["baseline"]
        d["has_initial"]=old.get("nonzero",False)
    case=d["case"];h,t=case["heads"],case["tokens"];n=t//32
    q,k,v,g,beta,alog,dt,initial=d["inputs"]
    factors=d["factors"].reshape(n,h,-1)
    def matrix(chunk,offset,rows,cols):
        return factors[chunk,:,offset:offset+rows*cols*2].contiguous().view(torch.bfloat16).reshape(h,rows,cols).float()
    sys.path[:0]=[str(ROOT/"tests/atk/chunk_kda_fwd"),str(ROOT/"tests")]
    from executor_chunk_kda_fwd import _PreparedInputs,_reference_impl
    from kda_mixed_tolerance import comparator
    prepared=_PreparedInputs(q=q.double(),k=k.double(),v=v.double(),g=g.double(),beta=beta.double(),
        A_log=alog.double(),dt_bias=dt.double(),initial_state=initial.double().reshape(1,h,128,128) if d.get("has_initial") else None,
        cu_seqlens=None,chunk_indices=None,seed=20261201)
    spec=dict(layout="BSND",T=t,HV=h,K=128,chunk_size=32,scale=128**-.5,safe_gate=True,lower_bound=-5.,
        use_gate_in_kernel=True,use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,epsilon=1e-6,
        output_final_state=True,disable_recompute=False,return_intermediate_states=False,state_v_first=False)
    expected=_reference_impl(prepared,spec)[0]
    compare,rule=comparator(ROOT/"tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json")
    bf=lambda x:x.bfloat16().float()
    report=[]
    for variant in ("original","wu_bf16","wu_float","wu_dual","wu_float_state"):
        state=initial.float().reshape(h,128,128).clone() if d.get("has_initial") else torch.zeros((h,128,128));out=[]
        for j in range(n):
            qp=matrix(j,0,32,128);kp=matrix(j,8192,32,128);kr=matrix(j,16384,32,128)
            m=matrix(j,24576,32,32);aa=matrix(j,26624,32,32)
            meta=factors[j,:,28672:29312].contiguous().view(torch.float32).reshape(h,160)
            weights=meta[:,:32,None];gamma=meta[:,32:,None]
            vv=v[0,j*32:(j+1)*32].permute(1,0,2).float()
            projected=bf(state)
            if variant=="original":
                dd=kp@projected
                if "d" in case["config"].split("_")[0] and not case["config"].startswith("old"):dd=bf(dd)
                yy=bf(m@bf(weights*(vv-dd)))
            elif variant=="wu_bf16":
                uu=m@bf(weights*vv);ww=bf(m@bf(weights*kp));yy=bf(uu-ww@projected)
            else:
                uu=m@(weights*vv);ww=m@(weights*kp)
                if variant=="wu_dual":
                    high=bf(ww);low=bf(ww-high);yy=bf((uu-high@projected)-low@projected)
                elif variant=="wu_float_state":yy=bf(uu-ww@projected)
                else:yy=bf(uu-ww@projected)
            oo=bf(qp@projected+aa@yy);out.append(oo.permute(1,0,2))
            delta=kr.transpose(1,2)@yy
            if "l" in case["config"].split("_")[0] and not case["config"].startswith("old"):delta=bf(delta)
            state=gamma*state+delta
            if variant!="wu_float_state":state=bf(state)
        actual=torch.cat(out).unsqueeze(0).bfloat16()
        def nrmse(x,y):return float((x.double()-y.double()).square().mean().sqrt()/y.double().square().mean().sqrt())
        row=dict(variant=variant,baseline_nrmse=nrmse(actual,d["baseline_output"]),fp64_nrmse=nrmse(actual,expected),
            mixed=compare(actual,expected,"attn_out"))
        report.append(row);print(json.dumps(row),flush=True)
    a.output.write_text(json.dumps(dict(case=case["id"],scope="CPU real-factor mathematical feasibility only",rule=rule,rows=report),indent=2)+"\n")


if __name__=="__main__":main()
