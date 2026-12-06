#!/usr/bin/env python3
"""Run unchanged original CPU factory and require every raw storage byte to match A3."""
import argparse,ast,dataclasses,hashlib,json,sys,types
from pathlib import Path
from typing import Optional

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scripts/kda_c32_autonomous'))
from validate_public_native import tensor_sha,file_sha

def original_factory(torch):
    path=ROOT/'tests/atk/chunk_kda_fwd/executor_chunk_kda_fwd.py'
    source=ast.parse(path.read_text())
    names={'_PreparedInputs','_as_bool','_parse_cu','_canonical_chunk_indices','_target_dtype',
        '_random_quantized','_normal_quantized','_layout_from_bsnd','_layout_to_bsnd','_prepare_inputs'}
    selected=[n for n in source.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    selected += [n for n in source.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_DTYPES' for t in n.targets)]
    assert {n.name for n in selected if isinstance(n,(ast.ClassDef,ast.FunctionDef))}==names
    module=types.ModuleType('a2_unchanged_original_factory');sys.modules[module.__name__]=module
    module.__dict__.update(torch=torch,dataclass=dataclasses.dataclass,Optional=Optional)
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    tree=ast.fix_missing_locations(ast.Module(body=[future]+sorted(selected,key=lambda n:n.lineno),type_ignores=[]))
    exec(compile(tree,str(path),'exec'),module.__dict__)
    return module,dict(source=str(path),source_sha256=file_sha(path),original_AST_sha256={
        getattr(n,'name','_DTYPES'):hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest() for n in selected})

def main():
    p=argparse.ArgumentParser();p.add_argument('--original-index',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--only-small',action='store_true');a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    import torch
    torch.set_num_threads(1)
    factory,proof=original_factory(torch)
    index=json.loads(a.original_index.read_text());paths=sorted({c['input_bank'] for c in index['cases']})
    template=next(c for c in json.loads((ROOT/'tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json').read_text()) if c['id']==508)
    results=[]
    for old in paths:
        original=index['reused_containers'][old];rows={t['key']:t for t in original['tensors']}
        b,t,h,k=rows['raw_inputs.0']['shape'];assert b==1 and k==128 and h in (4,8)
        if a.only_small and t>33:continue
        spec=json.loads(template['inputs'][2]['range_values'])
        spec.update(B=1,H=h,HV=h,K=128,V=128,T=t,layout='BSND',chunk_size=32,seed=20261201,
            q_dtype='bf16',g_dtype='fp32',beta_dtype='fp32',data_profile='chunk32_fused',
            use_gate_in_kernel=True,safe_gate=True,lower_bound=-5.,dt_bias=True,
            use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,epsilon=1e-6,
            allow_neg_eigval=False,use_exp2=True,state_v_first=False,initial_state=False,
            output_final_state=False,disable_recompute=False,return_intermediate_states=False,
            explicit_chunk_indices=False,cu_seqlens=None,scale=128**-.5)
        made=factory._prepare_inputs(spec,torch.empty(1,dtype=torch.bfloat16),torch.empty(1),high_precision=False,seed=20261201)
        raw=[made.q,made.k,made.v,made.g,made.beta,made.A_log,made.dt_bias]
        names=('q','k','v','g','beta','alog','dt');actual={n:tensor_sha(v) for n,v in zip(names,raw)}
        expected={n:rows['raw_inputs.'+str(i)]['logical_sha256'] for i,n in enumerate(names)}
        assert actual==expected,(old,actual,expected)
        bank=a.output/Path(old).name
        if bank.exists():
            previous=torch.load(bank,map_location='cpu',weights_only=False)
            assert all(tensor_sha(v)==expected[n] for n,v in zip(names,previous['raw_inputs']))
        else:torch.save(dict(raw_inputs=raw,input_sha256=actual,seed=20261201,profile='original case508 chunk32_fused'),bank)
        results.append(dict(original_bank=old,original_file_sha256=original['file_sha256'],A2_bank=str(bank),
            A2_file_sha256=file_sha(bank),input_sha256=actual,all_actual_logical_bytes_equal_original=True,heads=h,tokens=t))
        print('EXACT_ORIGINAL_BANK',h,t,flush=True)
        del made,raw
    report=dict(factory=proof,banks=results,torch=torch.__version__,python=sys.version,NPU_context=False,
        only_small=a.only_small,original_index_sha256=file_sha(a.original_index),validator_sha256=file_sha(Path(__file__)))
    (a.output/('small-proof.json' if a.only_small else 'exact-bank-proof.json')).write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
