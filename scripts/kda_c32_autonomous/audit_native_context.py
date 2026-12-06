#!/usr/bin/env python3
"""Audit actual native FULL final resident Gamma diagonal against metadata."""
import argparse,hashlib,json
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--context',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--compact-output',type=Path,help='save actual NPU outputs/workspace and input hashes, no regenerated FULL values')
    p.add_argument('--reference-context',type=Path,help='actual matched-input old factor slots for CubeCorr beta-K audit')
    a=p.parse_args()
    import torch
    torch.set_num_threads(1);ctx=torch.load(a.context,map_location='cpu',weights_only=False)
    assert ctx['native_resident'] and ctx['capture_scope'].startswith('actual final resident slots')
    h=ctx['case']['heads'];n=ctx['case']['tokens']//32;raw=ctx['pool_workspace'];rows=[]
    reference=torch.load(a.reference_context,map_location='cpu',weights_only=False) if a.reference_context else None
    cube_corr=ctx.get('cube_corr',ctx.get('cu_cube_corr',False))
    if cube_corr:
        assert reference is not None or 'resident_kplus' in ctx
        if reference is not None:
            assert reference['case']==ctx['case'] and reference['cu_seqlens']==ctx['cu_seqlens']
            assert reference['pool_layout']['head_bytes']==ctx['pool_layout']['head_bytes'] and reference['pool_layout']['slot_bytes']==ctx['pool_layout']['slot_bytes']
            if ctx.get('cu_parallel'):
                assert reference.get('cu_parallel') and reference['pool_layout']['tasks']==ctx['pool_layout']['tasks'],'per-sequence CubeCorr audit requires actual per-sequence reference slots; final-only Native slots cannot prove all sequences'
    slots=ctx['pool_layout'].get('slots',4);assert slots in (4,8)
    jobs=[(c,c,0) for c in range(max(0,n-slots),n)]
    if ctx.get('cu_parallel',False):
        assert h in (4,8) and ctx['pool_layout']['tasks']==3*h and ctx['pool_layout']['consumers']==(16 if ctx.get('cu_av_roles') else 8 if h==4 else 12)
        cuts=[int(x)//32 for x in ctx['cu_seqlens']];assert len(cuts)==4 and cuts[0]==0 and cuts[-1]==n
        jobs=[(cuts[seq]+local,local,seq) for seq in range(3) for local in range(max(0,cuts[seq+1]-cuts[seq]-4),cuts[seq+1]-cuts[seq])]
    for chunk,local,sequence in jobs:
        for head in range(h):
            layout=ctx['pool_layout'];slot_bytes=layout['slot_bytes'];head_bytes=layout['head_bytes']
            assert slot_bytes in (180*1024,204*1024) and head_bytes==slots*(slot_bytes+1024)
            logical=sequence*h+head if ctx.get('cu_parallel',False) else head
            slot=local%slots;base=logical*head_bytes+slot*slot_bytes;meta=logical*head_bytes+slots*slot_bytes+slot*1024
            g=raw[meta+128:meta+640].view(torch.float32).to(torch.bfloat16)
            if ctx.get('packed_gamma',False):
                actual=raw[base+148*1024:base+152*1024].view(torch.bfloat16).reshape(8,16,16)
                expected=torch.stack([torch.diag(g[b*16:(b+1)*16]) for b in range(8)])
            else:
                actual=raw[base+148*1024:base+180*1024].view(torch.bfloat16).reshape(128,128)
                expected=torch.diag(g)
            # Off-diagonal sign zeros from gamma*+0 must also agree.
            equal=torch.equal(actual.view(torch.uint8),expected.view(torch.uint8))
            row=dict(chunk=chunk,head=head,gamma_diagonal_uint8_equal=equal,finite=bool(torch.isfinite(actual).all()))
            if ctx.get('cu_parallel',False):row.update(sequence=sequence,local_chunk=local,logical_task=logical)
            if ctx.get('pack_v',False):
                packed=raw[base+52*1024:base+60*1024].view(torch.bfloat16).reshape(32,128)
                original=ctx['inputs'][2][0,chunk*32:(chunk+1)*32,head,:].contiguous() if 'inputs' in ctx else ctx['resident_input_v'][len(rows)]
                row['raw_v_uint8_equal']=torch.equal(packed.view(torch.uint8),original.view(torch.uint8))
            if cube_corr:
                beta=raw[meta:meta+128].view(torch.float32)
                old_k=reference['pool_workspace'][base+32*1024:base+40*1024].view(torch.bfloat16).reshape(32,128) if reference is not None else ctx['resident_kplus'][len(rows)]
                original=ctx['inputs'][2][0,chunk*32:(chunk+1)*32,head,:].contiguous() if 'inputs' in ctx else ctx['resident_input_v'][len(rows)]
                kn=raw[base+32*1024:base+40*1024].view(torch.bfloat16).reshape(32,128)
                bv=raw[base+52*1024:base+60*1024].view(torch.bfloat16).reshape(32,128)
                row['negative_beta_k_uint8_equal']=torch.equal(kn.view(torch.uint8),(-(old_k.float()*beta[:,None])).bfloat16().view(torch.uint8))
                row['beta_v_uint8_equal']=torch.equal(bv.view(torch.uint8),(original.float()*beta[:,None]).bfloat16().view(torch.uint8))
            if ctx.get('wu_gamma',False):
                assert slot_bytes==204*1024
                def bf(at,r,c):return raw[base+at:base+at+r*c*2].view(torch.bfloat16).reshape(r,c)
                m=bf(48*1024,32,32).double();kp=bf(32*1024,32,128)
                beta=raw[meta:meta+128].view(torch.float32)
                original=ctx['inputs'][2][0,chunk*32:(chunk+1)*32,head,:].contiguous() if 'inputs' in ctx else ctx['resident_input_v'][len(rows)]
                bv=bf(52*1024,32,128)
                if ctx.get('wu_m_beta',False):
                    mb=bf(68*1024,32,32)
                    row['beta_m_uint8_equal']=torch.equal(mb.view(torch.uint8),(m.float()*beta[None,:]).bfloat16().view(torch.uint8))
                    row['raw_v_uint8_equal']=torch.equal(bv.view(torch.uint8),original.view(torch.uint8))
                    m=mb.double();bk=kp
                else:
                    bk=bf(68*1024,32,128)
                    row['beta_k_uint8_equal']=torch.equal(bk.view(torch.uint8),(kp.float()*beta[:,None]).bfloat16().view(torch.uint8))
                    row['beta_v_uint8_equal']=torch.equal(bv.view(torch.uint8),(original.float()*beta[:,None]).bfloat16().view(torch.uint8))
                left_w=m
                if ctx.get('wu_cube_y',False):
                    assert ctx.get('wu_m_beta')
                    negative=bf(70*1024,32,32)
                    row['negative_beta_m_uint8_equal']=torch.equal(negative.view(torch.uint8),(-mb).view(torch.uint8))
                    left_w=negative.double()
                    products=[('W_bf16',bf(180*1024,32,128),left_w,bk),('U_bf16',bf(188*1024,32,128),m,bv)]
                else:products=[('W_bf16',bf(180*1024,32,128),left_w,bk),('U_fp32',raw[base+188*1024:base+204*1024].view(torch.float32).reshape(32,128),m,bv)]
                for name,actual,left,right in products:
                    right=right.double();value=left@right;uf=2**-24;ub=2**-8
                    bound=(32*uf/(1-32*uf))*(left.abs()@right.abs())
                    if name.endswith('_bf16'):bound=(1+ub)*bound+ub*value.abs()+2**-134
                    delta=(actual.double()-value).abs();passed=bool(torch.isfinite(actual).all()) and bool((delta<=bound+torch.finfo(torch.float32).tiny).all())
                    row[name]=dict(pass_bound=passed,max_abs=float(delta.max()),max_bound=float(bound.max()),max_bound_ratio=float((delta/bound.clamp_min(1e-300)).max()))
            rows.append(row)
    report=dict(scope='actual final resident Gamma only; not every chunk and not a speed result',
        context_sha256=hashlib.sha256(a.context.read_bytes()).hexdigest(),auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        loaded_case=ctx['case'],rows=rows,passed=all(r['gamma_diagonal_uint8_equal'] and r['finite'] and r.get('raw_v_uint8_equal',True) for r in rows))
    report['gamma_storage']='eight packed NZ diagonal fractals only' if ctx.get('packed_gamma',False) else 'dense ND diagonal'
    if cube_corr:
        eye=raw[-2048:].view(torch.bfloat16).reshape(32,32)
        report['cube_corr_identity_uint8_equal']=torch.equal(eye.view(torch.uint8),torch.eye(32).bfloat16().view(torch.uint8))
        report['scope']='actual final per-sequence slots: Gamma, negative beta-K against matched actual old K factors, beta-V and Cube identity; not every chunk or a speed result'
        report['passed'] &= report['cube_corr_identity_uint8_equal'] and all(r['negative_beta_k_uint8_equal'] and r['beta_v_uint8_equal'] for r in rows)
        if reference is not None:report['reference_context_sha256']=hashlib.sha256(a.reference_context.read_bytes()).hexdigest()
    if ctx.get('wu_gamma',False):
        report['scope']='actual final resident Gamma, online beta operands and W/U dot bounds; not every chunk or a speed result'
        u_key='U_bf16' if ctx.get('wu_cube_y',False) else 'U_fp32'
        report['passed'] &= all((r['beta_m_uint8_equal'] and r['raw_v_uint8_equal'] if ctx.get('wu_m_beta',False) else r['beta_k_uint8_equal'] and r['beta_v_uint8_equal']) and r['W_bf16']['pass_bound'] and r[u_key]['pass_bound'] and r.get('negative_beta_m_uint8_equal',True) for r in rows)
        report['operand_scaling']='M columns' if ctx.get('wu_m_beta',False) else 'Kplus/V rows'
    if ctx.get('wu_cube_y',False):
        assert ctx['pool_layout']['identity_bytes']==34*1024
        identity_at=raw.numel()-34*1024
        eye=raw[identity_at+32*1024:identity_at+34*1024].view(torch.bfloat16).reshape(32,32)
        report['cube_identity_uint8_equal']=torch.equal(eye.view(torch.uint8),torch.eye(32).bfloat16().view(torch.uint8))
        report['gamma_zero_matrix_uint8_equal']=bool((raw[identity_at:identity_at+32*1024]==0).all())
        report['passed'] &= report['cube_identity_uint8_equal'] and report['gamma_zero_matrix_uint8_equal']
        report['products']='negative BF16 W and BF16 U; no FP32 U export'
    if a.compact_output:
        item={k:ctx[k] for k in ('case','native_resident','capture_scope','pool_workspace','pool_layout','candidate_output','candidate_state')}
        item['packed_gamma']=ctx.get('packed_gamma',False)
        item['pack_v']=ctx.get('pack_v',False)
        item['wu_gamma']=ctx.get('wu_gamma',False)
        item['wu_m_beta']=ctx.get('wu_m_beta',False)
        item['wu_cube_y']=ctx.get('wu_cube_y',False)
        item['cu_parallel']=ctx.get('cu_parallel',False)
        item['cu_av_roles']=ctx.get('cu_av_roles',False)
        item['cu_cube_corr']=ctx.get('cu_cube_corr',False)
        item['cube_corr']=cube_corr
        item['cu_seqlens']=ctx.get('cu_seqlens')
        if ctx.get('pack_v',False) or ctx.get('wu_gamma',False):
            item['resident_input_v']=torch.stack([ctx['inputs'][2][0,c*32:(c+1)*32,head,:].contiguous() for c in range(max(0,n-4),n) for head in range(h)])
        if cube_corr:
            item['resident_input_v']=torch.stack([ctx['inputs'][2][0,c*32:(c+1)*32,head,:].contiguous() for c,local,seq in jobs for head in range(h)])
            item['resident_kplus']=torch.stack([reference['pool_workspace'][((seq*h+head)*ctx['pool_layout']['head_bytes']+(local%slots)*ctx['pool_layout']['slot_bytes'])+32*1024:((seq*h+head)*ctx['pool_layout']['head_bytes']+(local%slots)*ctx['pool_layout']['slot_bytes'])+40*1024].view(torch.bfloat16).reshape(32,128) for c,local,seq in jobs for head in range(h)])
        item['input_identity']=[dict(shape=list(z.shape),dtype=str(z.dtype),sha256=hashlib.sha256(z.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()) for z in ctx['inputs']]
        item['original_context_sha256']=report['context_sha256']
        torch.save(item,a.compact_output)
        report['compact_context_sha256']=hashlib.sha256(a.compact_output.read_bytes()).hexdigest()
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=report['passed'],jobs=len(rows))))
    assert report['passed']
if __name__=='__main__':main()
