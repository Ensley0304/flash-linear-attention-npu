#!/usr/bin/env python3
"""Private complete online Gamma/Y/L1-state forward; does not install or route."""
import argparse,hashlib,json,os,shutil,subprocess
from pathlib import Path
from selected_contract import ROOT,read_cases,build_options
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',default='h4-t16384-dense')
    p.add_argument('--value-bands',type=int,choices=(1,2),default=1)
    p.add_argument('--y-full-fix',action='store_true')
    p.add_argument('--trace',action='store_true',help='diagnostic scalar waits; not performance evidence')
    p.add_argument('--packed-gamma',action='store_true',help='eight online diagonal NZ fractals; unchanged Gamma arithmetic')
    p.add_argument('--v-batch',action='store_true',help='one strided V copy instead of sixteen row copies; unchanged arithmetic')
    p.add_argument('--merged-ready',action='store_true',help='acquire factors and Gamma together after actual Gamma DMA retirement')
    a=p.parse_args();home=Path(os.environ['ASCEND_HOME_PATH']);a.output.mkdir(parents=True,exist_ok=True)
    cases={c['key']:c for c in read_cases()['cases'] if a.case in ('all',c['id']) and not c['varlen']}
    if not cases:p.error('dense H4/H8 only')
    rows=[]
    for key,case in cases.items():
        entry='chunk_kda_c32_native_resident_'+key+(f'_vb{a.value_bands}' if a.value_bands!=1 else '')
        if a.y_full_fix:entry+='_yfull'
        if a.trace:entry+='_trace'
        if a.packed_gamma:entry+='_gp'
        if a.v_batch:entry+='_vread'
        if a.merged_ready:entry+='_join'
        options=dict(build_options(case),NATIVE_ENTRY=entry,KDA_NATIVE_VALUE_BANDS=a.value_bands,KDA_C32_Y_FULL_FIX=a.y_full_fix,KDA_NATIVE_TRACE=a.trace)
        options['KDA_NATIVE_PACKED_GAMMA']=a.packed_gamma
        options['KDA_NATIVE_V_BATCH']=a.v_batch
        options['KDA_NATIVE_MERGED_READY']=a.merged_ready
        cmd=['bisheng','-xcce','-std=c++17','-O2','--cce-aicore-arch=dav-c220','--cce-aicore-only']
        cmd+=['-I'+str(home/x) for x in ('asc','asc/include','asc/include/basic_api','aarch64-linux/ascendc/include/highlevel_api')]
        cmd+=[f'-D{k}={str(v).lower() if isinstance(v,bool) else v}' for k,v in options.items()]
        target=a.output/(key+'.o');cmd+=['-c','tests/compile/chunk_kda_c32_native_resident.cpp','-o',str(target)]
        with target.with_suffix('.log').open('w') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        rows.append(dict(key=key,entry=entry,file=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),command=cmd))
    # Include .inc dependencies as well as headers, fixing older builders' omission.
    paths=list((ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22').glob('*.h'))
    paths+=list((ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22').glob('*.inc'))
    paths+=[ROOT/'tests/compile/chunk_kda_c32_native_resident.cpp',Path(__file__).resolve()]
    for source in paths:
        dest=a.output/'sources'/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    receipt=dict(objects=rows,family='native_resident',native_resident=True,math_changed=True,blocks=20,
        trace_enabled=a.trace,matrix_add=False,rank_update=False,pool=True,value_bands=a.value_bands,y_full_fix=a.y_full_fix,packed_gamma=a.packed_gamma,v_batch=a.v_batch,merged_ready=a.merged_ready,
        pool_layout=dict(slot_bytes=180*1024,head_bytes=4*181*1024,consumer_scratch_bytes=180*1024,flags_bytes_per_head=3648*a.value_bands+512,identity_bytes=32*1024),
        products_offset=None,product_bytes=dict(bf16=0,dual=None),
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        sources={x.relative_to(ROOT).as_posix():hashlib.sha256(x.read_bytes()).hexdigest() for x in paths})
    (a.output/'map-build.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(receipt=str(a.output/'map-build.json'),objects=len(rows))))
if __name__=='__main__':main()
