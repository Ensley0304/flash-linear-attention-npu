#!/usr/bin/env python3
"""CPU numeric feasibility using real NPU factors. No performance claim."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from selected_contract import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--context",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--variants",default="original,wu_bf16,wu_float,wu_dual,wu_float_state")
    p.add_argument("--nonzero-initial",action="store_true",help="extra CPU stress, never substitutes a model row")
    a=p.parse_args()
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
    baseline_initial_matches=not a.nonzero_initial or bool(d.get("has_initial"))
    if a.nonzero_initial:d["has_initial"]=True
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
    variants=a.variants.split(",")
    assert all(x in ("original","wu_bf16","wu_float","wu_dual","wu_float_state","map_bf16","map_dual","map_float","map_bf16_b","map_dual_b","rank_r_bf16","gamma_diag","gamma_diag_dual","wu_gamma_diag","wu_mbeta_gamma_diag","wu_mbeta_gamma_cube_y") for x in variants)
    for variant in variants:
        state=initial.float().reshape(h,128,128).clone() if d.get("has_initial") else torch.zeros((h,128,128));out=[]
        if variant!="wu_float_state":state=bf(state)
        for j in range(n):
            qp=matrix(j,0,32,128);kp=matrix(j,8192,32,128);kr=matrix(j,16384,32,128)
            m=matrix(j,24576,32,32);aa=matrix(j,26624,32,32)
            meta=factors[j,:,28672:29312].contiguous().view(torch.float32).reshape(h,160)
            weights=meta[:,:32,None];gamma=meta[:,32:,None]
            vv=v[0,j*32:(j+1)*32].permute(1,0,2).float()
            projected=bf(state)
            if variant in ("original","gamma_diag","gamma_diag_dual"):
                dd=kp@projected
                if "d" in case["config"].split("_")[0] and not case["config"].startswith("old"):dd=bf(dd)
                yy=bf(m@bf(weights*(vv-dd)))
            elif variant in ("wu_mbeta_gamma_diag","wu_mbeta_gamma_cube_y"):
                # Move beta to M's columns, reducing online operand scaling
                # from two 32x128 matrices to one 32x32 matrix. New rounding
                # needs original precision; this is CPU feasibility only.
                mb=bf(m*weights.transpose(1,2));uu=mb@vv;ww=bf(mb@kp)
                yy=bf((bf(uu) if variant=="wu_mbeta_gamma_cube_y" else uu)-ww@projected)
            elif variant in ("wu_bf16","rank_r_bf16","wu_gamma_diag") or variant.startswith("map_"):
                uu=m@bf(weights*vv);ww=bf(m@bf(weights*kp));yy=bf(uu-ww@projected)
            else:
                uu=m@(weights*vv);ww=m@(weights*kp)
                if variant=="wu_dual":
                    high=bf(ww);low=bf(ww-high);yy=bf((uu-high@projected)-low@projected)
                elif variant=="wu_float_state":yy=bf(uu-ww@projected)
                else:yy=bf(uu-ww@projected)
            oo=bf(qp@projected+aa@yy);out.append(oo.permute(1,0,2))
            if variant in ("gamma_diag","gamma_diag_dual","wu_gamma_diag","wu_mbeta_gamma_diag","wu_mbeta_gamma_cube_y"):
                high=bf(gamma);delta=kr.transpose(1,2)@yy
                state=high*projected
                if variant=="gamma_diag_dual":state=state+bf(gamma-high)*projected
                state=state+delta
            elif variant=="rank_r_bf16":
                bb=kr.transpose(1,2)@bf(uu)
                state=bf(gamma*projected+bb)-kr.transpose(1,2)@bf(ww@projected)
            elif variant.startswith("map_"):
                # B and F are generated online from real factors in a future
                # implementation. This CPU model alone is not a kernel gain.
                ff=torch.diag_embed(gamma.squeeze(-1))-kr.transpose(1,2)@ww
                bb=kr.transpose(1,2)@bf(uu)
                base_variant=variant[:-2] if variant.endswith("_b") else variant
                if variant.endswith("_b"):bb=bf(bb)
                if base_variant=="map_bf16":state=bf(ff)@projected+bb
                elif base_variant=="map_dual":
                    high=bf(ff);low=bf(ff-high)
                    state=(high@projected+low@projected)+bb
                else:state=ff@projected+bb
            else:
                delta=kr.transpose(1,2)@yy
                if "l" in case["config"].split("_")[0] and not case["config"].startswith("old"):delta=bf(delta)
                state=gamma*state+delta
            if variant!="wu_float_state":state=bf(state)
        actual=torch.cat(out).unsqueeze(0).bfloat16()
        def nrmse(x,y):return float((x.double()-y.double()).square().mean().sqrt()/y.double().square().mean().sqrt())
        row=dict(variant=variant,baseline_nrmse=nrmse(actual,d["baseline_output"]) if baseline_initial_matches else None,fp64_nrmse=nrmse(actual,expected),
            mixed=compare(actual,expected,"attn_out"))
        report.append(row);print(json.dumps(row),flush=True)
    a.output.write_text(json.dumps(dict(case=case["id"],scope="CPU real-factor mathematical feasibility only",
        weak_gate_stress=d.get("weak",False),nonzero_initial=bool(d.get("has_initial")),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rule=rule,rows=report),indent=2)+"\n")


if __name__=="__main__":main()
