#!/usr/bin/env python3
"""Original case508 CPU comparison of exact A2 outputs against immutable FP64 containers."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(os.environ['FLASH_KDA_C32_REFERENCE_ROOT']) if 'FLASH_KDA_C32_REFERENCE_ROOT' in os.environ else Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scripts/kda_c32_autonomous'))
from validate_public_native import tensor_sha,file_sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--contexts',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--expected-cases',type=int,default=17)
    a=p.parse_args();files=sorted(a.contexts.glob('*/result.json'))
    assert len(files)==a.expected_cases,('incomplete input exchange',len(files),a.expected_cases)
    a.output.mkdir(exist_ok=False)
    import torch
    torch.set_num_threads(1);sys.path.insert(0,str(ROOT/'tests'))
    from kda_mixed_tolerance import comparator
    compare,rule=comparator(ROOT/'tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json')
    assert rule['sha256']=='a817e2281cc4b541481ca9f943ff3d2359d71a2866072ae510e71631f37e3ab2'
    results=[];hashed={}
    def checkfile(path,digest):
        if path not in hashed:hashed[path]=file_sha(path)
        assert hashed[path]==digest,path
    for result in files:
        d=json.loads(result.read_text());case=d['case'];assert d['functional_pass'] and d['output_nonfinite']==0
        f=result.with_name('actual.pt');assert file_sha(f)==d['actual_file_sha256']
        ctx=torch.load(f,map_location='cpu',weights_only=False);actual=ctx['actual_output']
        assert tensor_sha(actual)==d['actual_sha256'] and ctx['input_sha256']==d['input_sha256']==d['A2_bank']['input_sha256']
        ref=d['original_FP64_reference'];checkfile(ref['container'],ref['file_sha256'])
        golden=torch.load(ref['container'],map_location='cpu',weights_only=False)[ref['key']]
        assert golden.dtype==torch.float64 and tensor_sha(golden)==ref['tensor_storage_sha256']
        checkfile(d['A2_bank']['original_bank'],d['A2_bank']['original_file_sha256'])
        old=d['original_A3_actual'];checkfile(old['path'],old['file_sha256'])
        old_actual=torch.load(old['path'],map_location='cpu',weights_only=False)['actual_output']
        old_key=next(t for t in old['tensors'] if t['key']=='actual_output');assert tensor_sha(old_actual)==old_key['logical_sha256']
        uint8_equal=torch.equal(actual.contiguous().view(torch.uint8),old_actual.contiguous().view(torch.uint8))
        whole=compare(actual,golden,'A2_attention');heads=[];windows=[]
        for h in range(case['heads']):heads.append(compare(actual[:,:,h].contiguous(),golden[:,:,h].contiguous(),'head_'+str(h)))
        cuts=case.get('cu') or [0,case['tokens']]
        for seq,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
            for h in range(case['heads']):
                for side,width in [(s,w) for w in (32,64,128,256) for s in ('first','last')]+[('tail',1),('tail',31)]:
                    left,right=(lo,min(hi,lo+width)) if side=='first' else (max(lo,hi-width),hi)
                    windows.append(dict(seq=seq,head=h,side=side,width=width,mixed=compare(actual[:,left:right,h].contiguous(),golden[:,left:right,h].contiguous(),'window')))
        negatives=[]
        if case['id']=='h4-t8192-dense':
            wrong=actual.clone();wrong[:,:,0].zero_();negatives=[compare(torch.zeros_like(actual),golden,'negative_zero'),compare(wrong,golden,'negative_head0')]
            assert all(not x['result'] for x in negatives)
        assert whole['result'] and all(x['result'] for x in heads) and all(x['mixed']['result'] for x in windows)
        assert torch.isfinite(actual).all()
        report=dict(case=case,precision_pass=True,whole=whole,heads=heads,seq_windows=windows,nonfinite=0,
            actual_file=str(f),actual_file_sha256=d['actual_file_sha256'],actual_storage_sha256=d['actual_sha256'],
            original_rule=rule,original_FP64_reference=ref,fresh_original_FP64=False,reused_original_FP64_actual_bytes_verified=True,
            A2_A3_uint8_equal=uint8_equal,A2_A3_max_abs_diff=float((actual.float()-old_actual.float()).abs().max()),
            input_sha256=d['input_sha256'],negative_controls=negatives,validator_sha256=file_sha(Path(__file__)),NPU_context=False)
        (a.output/(case['id']+'.json')).write_text(json.dumps(report,indent=2));results.append(report)
        print('A2_ORIGINAL_MIXED_PASS',case['id'],'A3_byte_equal',uint8_equal,flush=True)
        del actual,golden,old_actual,ctx
    (a.output/'summary.json').write_text(json.dumps(dict(cases=len(results),whole=len(results),heads=sum(len(d['heads']) for d in results),windows=sum(len(d['seq_windows']) for d in results),all_pass=True,original_rule=rule,NPU_context=False),indent=2))
if __name__=='__main__':main()
