#!/usr/bin/env python3
"""Build the private H8 dense eight-slot FULL, or its actual original-factor control."""
import argparse,hashlib,json,os,re,shutil,subprocess
from pathlib import Path
from selected_contract import ROOT,read_cases,build_options

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',choices=('h8-t16384-dense','h8-t131072-dense'),default='h8-t16384-dense')
    p.add_argument('--variant-tag',required=True)
    p.add_argument('--factor-reference',action='store_true',help='original Native B1 math with actual eight-slot Kplus/Gamma; diagnostic control')
    a=p.parse_args()
    if not re.fullmatch('[a-z0-9_]+',a.variant_tag):p.error('tag must contain lowercase letters, digits or underscores')
    if a.output.exists():p.error('use a fresh build directory')
    a.output.mkdir(parents=True)
    home=Path(os.environ['ASCEND_HOME_PATH'])
    case=next(c for c in read_cases()['cases'] if c['id']==a.case)
    bands=1 if a.factor_reference else 2
    family='native_h8_slots8' if a.factor_reference else 'native_h8_cube_corr'
    source='tests/compile/chunk_kda_c32_'+family+'.cpp'
    entry='chunk_kda_c32_peak_'+family+'_'+a.variant_tag
    options=dict(build_options(case),NATIVE_ENTRY=entry,KDA_NATIVE_VALUE_BANDS=bands,
        KDA_C32_Y_FULL_FIX=True,KDA_NATIVE_TRACE=False,KDA_NATIVE_PACKED_GAMMA=True,
        KDA_NATIVE_V_BATCH=False,KDA_NATIVE_MERGED_READY=False,KDA_NATIVE_PACK_V=False,
        KDA_NATIVE_SINGLE_FREE=a.factor_reference,KDA_C32_GATE_INPUT_BATCH=True,
        KDA_NATIVE_GATE_PREINDEX=True,KDA_C32_GATE_PREFIX_REPEAT_SCAN=True,
        KDA_C32_PREPARE_QK_BATCH=True,KDA_C32_FACTOR_SUB_BATCH=True)
    cmd=['bisheng','-xcce','-std=c++17','-O2','--cce-aicore-arch=dav-c220','--cce-aicore-only']
    cmd+=['-I'+str(home/x) for x in ('asc','asc/include','asc/include/basic_api','aarch64-linux/ascendc/include/highlevel_api')]
    cmd+=[f'-D{k}={str(v).lower() if isinstance(v,bool) else v}' for k,v in options.items()]
    target=a.output/(case['key']+'.o');cmd+=['-c',source,'-o',str(target)]
    with target.with_suffix('.log').open('w') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    paths=list((ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22').glob('*.h'))
    paths+=list((ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22').glob('*.inc'))
    paths += [ROOT/source,Path(__file__).resolve(),ROOT/'scripts/kda_c32_autonomous/selected_contract.py',
        ROOT/'scripts/kda_c32_autonomous/validate_peak_state_map.py']
    for path in paths:
        dest=a.output/'sources'/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
    layout=dict(slot_bytes=180*1024,head_bytes=8*181*1024,consumer_scratch_bytes=180*1024,
        flags_bytes_per_head=7232*bands+1024,identity_bytes=32*1024,slots=8)
    if not a.factor_reference:layout['cube_corr_identity_bytes']=2048
    workspace=8*(8*181*1024+(180*1024+7232)*bands+1024)+(32 if a.factor_reference else 34)*1024
    receipt=dict(objects=[dict(key=case['key'],entry=entry,file=target.name,
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),command=cmd)],family=family,
        native_resident=True,native_h8_slots8=a.factor_reference,h8_cube_corr=not a.factor_reference,
        native_varlen_supported=False,math_changed=True,blocks=20,trace_enabled=False,
        matrix_add=False,rank_update=False,pool=True,value_bands=bands,head_group=1,
        y_full_fix=True,packed_gamma=True,pack_v=False,prepare_batch='on',
        single_free=a.factor_reference,gate_input_batch=True,gate_preindex=True,gate_prefix_repeat_scan=True,
        roles=dict(score_aic=20-8*bands,state_aic=8*bands,s0_aiv=24 if a.factor_reference else 40,corr_aiv=16 if a.factor_reference else 0),
        workspace_bytes=workspace,pool_layout=layout,products_offset=None,product_bytes=dict(bf16=0,dual=None),
        free_protocol='all value-band final MTE2 readers joined before shared factor slot reuse',
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        sources={x.relative_to(ROOT).as_posix():hashlib.sha256(x.read_bytes()).hexdigest() for x in paths})
    (a.output/'map-build.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(build=str(a.output),family=family,sha256=receipt['objects'][0]['sha256'],workspace_bytes=workspace)))

if __name__=='__main__':main()
