#!/usr/bin/env python3
"""FP64 bounds for products exported AFTER an actual complete online FULL."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--context',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import torch
    torch.set_num_threads(1)
    data=torch.load(a.context,map_location='cpu',weights_only=False)
    h=data['case']['heads'];count=len(data['factor_jobs']) if 'factor_jobs' in data else data['case']['tokens']//32*h;dual=data['dual'];size=data['product_bytes'];madd=data.get('matrix_add',False);rank=data.get('rank_update',False)
    chosen=sorted(set(range(min(count,2*h)))|set(range(max(0,count-20),count)))
    factor=data['factors'].reshape(count,-1)[chosen].contiguous()
    products=data['products'].reshape(count,size)[chosen].contiguous();jobs=len(chosen)
    def bf(buf,at,r,c):return buf[:,at:at+r*c*2].contiguous().view(torch.bfloat16).reshape(jobs,r,c)
    def fp(buf,at,r,c):return buf[:,at:at+r*c*4].contiguous().view(torch.float32).reshape(jobs,r,c)
    m=bf(factor,24576,32,32).double();kp=bf(factor,8192,32,128);kr=bf(factor,16384,32,128).double()
    meta=fp(factor,28672,1,160).reshape(jobs,160)
    actual_jobs=[data.get('factor_jobs',list(range(count)))[j] for j in chosen]
    vv=data['audit_values'][chosen] if 'audit_values' in data else torch.stack([data['inputs'][2][0,(j//h)*32:(j//h+1)*32,j%h,:] for j in actual_jobs])
    bk=(kp.float()*meta[:,:32,None]).bfloat16().double();bv=(vv.float()*meta[:,:32,None]).bfloat16().double()
    bo=0 if rank else (64 if dual else 32)*1024;wo=bo+(32 if madd else 64)*1024;uo=wo+8*1024
    w=bf(products,wo,32,128);u=fp(products,uo,32,128);b=bf(products,bo,128,128) if madd else fp(products,bo,128,128)
    hi=bf(products,0,128,128)
    tiny=torch.finfo(torch.float32).tiny;uf=2**-24;ub=2**-8;rows=[]
    def error(left,right):
        value=left@right;k=left.shape[-1]
        return value,(k*uf/(1-k*uf))*(left.abs()@right.abs())
    def check(name,actual,expected,bound):
        delta=(actual.double()-expected).abs();passed=bool(torch.isfinite(actual).all()) and bool((delta<=bound+tiny).all())
        rows.append(dict(name=name,passed=passed,max_abs=float(delta.max()),max_bound=float(bound.max()),
            max_bound_ratio=float((delta/bound.clamp_min(1e-300)).max())))
    value,bound=error(m,bk)
    check('W_bf16',w,value,(1+ub)*bound+ub*value.abs()+2**-134)
    value,bound=error(m,bv);check('U_fp32',u,value,bound)
    value,bound=error(kr.transpose(1,2),u.bfloat16().double())
    check('B_bf16' if madd else 'B_fp32',b,value,(1+ub)*bound+ub*value.abs()+2**-134 if madd else bound)
    if rank:
        negative=bf(products,uo+16*1024,32,128)
        check('negative_K_exact',negative,-kr,torch.zeros_like(kr))
        rows[-1]['uint8_equal']=torch.equal(negative.view(torch.int16),(-kr.bfloat16()).view(torch.int16))
        rows[-1]['passed'] &= rows[-1]['uint8_equal']
    else:
        value,bound=error(kr.transpose(1,2),w.double());gamma=torch.diag_embed(meta[:,32:].double())
        expected=gamma-value
        # FP32 dot, one FP32 subtraction, then BF16 (or hi/residual-low) RNE.
        float_bound=(1+uf)*bound+uf*(gamma.abs()+value.abs())
        if dual:
            low=bf(products,32*1024,128,128);actual=hi.double()+low.double()
            relative=ub*(ub+uf+ub*uf)
        else:actual=hi;relative=ub
        check('F_dual' if dual else 'F_bf16',actual,expected,(1+relative)*float_bound+relative*expected.abs()+2**-132)
    with a.context.open('rb') as f:context_sha256=hashlib.file_digest(f,'sha256').hexdigest()
    report=dict(scope='CPU FP64 audit of products from actual online single-launch FULL; not timing',
        context_sha256=context_sha256,auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        case=data['case'],dual=dual,samples=actual_jobs,capture_scope=data.get('capture_scope','all online products'),checks=rows,passed=all(x['passed'] for x in rows))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
