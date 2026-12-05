#!/usr/bin/env python3
"""Retain actual FULL output and resident product evidence without all raw inputs.

This is CPU-only evidence compaction, never a kernel input or a performance run.
Original input byte hashes remain available for independent factory verification.
"""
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
    assert data.get('pool') and 'candidate_output' in data,'complete successful pooled context required'
    h=data['case']['heads'];jobs=data['factor_jobs']
    def digest(tensor):
        raw=tensor.contiguous().view(torch.uint8).numpy().tobytes()
        return dict(shape=list(tensor.shape),dtype=str(tensor.dtype),sha256=hashlib.sha256(raw).hexdigest())
    names=('q','k','v','g','beta','A_log','dt_bias','initial')
    identity={name:digest(x) for name,x in zip(names,data['inputs'])}
    with a.context.open('rb') as f:source_sha=hashlib.file_digest(f,'sha256').hexdigest()
    keep={name:data[name] for name in ('case','weak','model_case','diagnostic_tokens','factors','products','factor_jobs',
        'product_bytes','dual','matrix_add','rank_update','pool','pool_layout','candidate_output','candidate_state')}
    keep.update(format='state-map-compact-evidence-v1',input_identity=identity,original_context_sha256=source_sha,
        capture_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        capture_scope='actual complete FULL output; final resident product slots; selected raw V rows; no CPU products uploaded',
        audit_values=torch.stack([data['inputs'][2][0,(job//h)*32:(job//h+1)*32,job%h,:] for job in jobs]))
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.save(keep,a.output)
    with a.output.open('rb') as f:output_sha=hashlib.file_digest(f,'sha256').hexdigest()
    report=dict(scope=keep['capture_scope'],case=data['case']['id'],factor_jobs=jobs,input_identity=identity,
        original_context_sha256=source_sha,compact_sha256=output_sha,capture_script_sha256=keep['capture_script_sha256'],
        candidate_output=digest(data['candidate_output']),candidate_state=digest(data['candidate_state']))
    a.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(case=report['case'],compact_sha256=output_sha,jobs=len(jobs))),flush=True)


if __name__=='__main__':main()
