#!/usr/bin/env python3
"""Audit actual native FULL final resident Gamma diagonal against metadata."""
import argparse,hashlib,json
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--context',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--compact-output',type=Path,help='save actual NPU outputs/workspace and input hashes, no regenerated FULL values')
    a=p.parse_args()
    import torch
    torch.set_num_threads(1);ctx=torch.load(a.context,map_location='cpu',weights_only=False)
    assert ctx['native_resident'] and ctx['capture_scope'].startswith('actual final resident slots')
    h=ctx['case']['heads'];n=ctx['case']['tokens']//32;raw=ctx['pool_workspace'];rows=[]
    for chunk in range(max(0,n-4),n):
        for head in range(h):
            slot=chunk%4;base=head*4*181*1024+slot*180*1024;meta=head*4*181*1024+4*180*1024+slot*1024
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
            if ctx.get('pack_v',False):
                packed=raw[base+52*1024:base+60*1024].view(torch.bfloat16).reshape(32,128)
                original=ctx['inputs'][2][0,chunk*32:(chunk+1)*32,head,:].contiguous() if 'inputs' in ctx else ctx['resident_input_v'][len(rows)]
                row['raw_v_uint8_equal']=torch.equal(packed.view(torch.uint8),original.view(torch.uint8))
            rows.append(row)
    report=dict(scope='actual final resident Gamma only; not every chunk and not a speed result',
        context_sha256=hashlib.sha256(a.context.read_bytes()).hexdigest(),auditor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        loaded_case=ctx['case'],rows=rows,passed=all(r['gamma_diagonal_uint8_equal'] and r['finite'] and r.get('raw_v_uint8_equal',True) for r in rows))
    report['gamma_storage']='eight packed NZ diagonal fractals only' if ctx.get('packed_gamma',False) else 'dense ND diagonal'
    if a.compact_output:
        item={k:ctx[k] for k in ('case','native_resident','capture_scope','pool_workspace','pool_layout','candidate_output','candidate_state')}
        item['packed_gamma']=ctx.get('packed_gamma',False)
        item['pack_v']=ctx.get('pack_v',False)
        item['cu_seqlens']=ctx.get('cu_seqlens')
        if ctx.get('pack_v',False):
            item['resident_input_v']=torch.stack([ctx['inputs'][2][0,c*32:(c+1)*32,head,:].contiguous() for c in range(max(0,n-4),n) for head in range(h)])
        item['input_identity']=[dict(shape=list(z.shape),dtype=str(z.dtype),sha256=hashlib.sha256(z.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()) for z in ctx['inputs']]
        item['original_context_sha256']=report['context_sha256']
        torch.save(item,a.compact_output)
        report['compact_context_sha256']=hashlib.sha256(a.compact_output.read_bytes()).hexdigest()
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=report['passed'],jobs=len(rows))))
    assert report['passed']
if __name__=='__main__':main()
