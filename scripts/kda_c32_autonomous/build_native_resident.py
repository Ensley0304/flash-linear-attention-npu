#!/usr/bin/env python3
"""Private complete online Gamma/Y/L1-state forward; does not install or route."""
import argparse,hashlib,json,os,shutil,subprocess
import re
from pathlib import Path
from selected_contract import ROOT,read_cases,build_options
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',default='h4-t16384-dense')
    p.add_argument('--value-bands',type=int,choices=(1,2,4),default=1)
    p.add_argument('--y-full-fix',action='store_true')
    p.add_argument('--trace',action='store_true',help='diagnostic scalar waits; not performance evidence')
    p.add_argument('--score-service-trace',action='store_true',help='diagnostic original Native H8 B2/P4 FULL; retire ready and score FIX to observe service, not production timing')
    p.add_argument('--packed-gamma',action='store_true',help='eight online diagonal NZ fractals; unchanged Gamma arithmetic')
    p.add_argument('--v-batch',action='store_true',help='one strided V copy instead of sixteen row copies; unchanged arithmetic')
    p.add_argument('--merged-ready',action='store_true',help='acquire factors and Gamma together after actual Gamma DMA retirement')
    p.add_argument('--head-group',type=int,choices=(1,2),default=1,help='two independent H chains interleaved per consumer')
    p.add_argument('--pair-wavefront',action='store_true',help='project one head next chunk immediately after its own state retires')
    p.add_argument('--pack-v',action='store_true',help='raw V packed online by producer before FactorEpoch, consumed by contiguous/strided local head reads')
    p.add_argument('--variant-tag',default='',help='distinct private entry suffix for source revisions')
    p.add_argument('--single-free',action='store_true',help='one AIC-owned Free epoch per head/value band; both AIV readers still joined')
    p.add_argument('--prepare-batch',choices=('route','on','off'),default='route',help='explicit norm/factor batching override; route preserves historical case flags')
    p.add_argument('--gate-input-batch',action='store_true',help='existing exact dt_bias broadcast and beta Gather; same inclusive prefix order')
    p.add_argument('--gate-preindex',action='store_true',help='fixed-owner Native producer initializes beta Gather indices once in128B persistent UB')
    p.add_argument('--gate-prefix-repeat-scan',action='store_true',help='five-level FP32 prefix with one contiguous repeat Add per level; changes summation order')
    p.add_argument('--dynamic-consumers',type=int,default=0,help='cyclic head schedule with two projected jobs per consumer and online BF16 GM state transfer')
    p.add_argument('--dynamic-opportunistic',action='store_true',help='project a second chain only when its state and factors are already available')
    p.add_argument('--wu-gamma',action='store_true',help='complete online W/U producer and original Gamma/Delta L1 state; Y=BF16(U-WH)')
    p.add_argument('--wu-early-project',action='store_true',help='compute independent QH/GammaH before waiting for W/U products; same arithmetic')
    p.add_argument('--wu-m-beta',action='store_true',help='scale M columns by beta once, then use raw Kplus/V for complete W/U; new BF16 rounding')
    p.add_argument('--wu-prune-ready',action='store_true',help='remove Gamma/duplicate Solve polls dominated by producer ProductsReady')
    p.add_argument('--wu-cube-y',action='store_true',help='complete Cube/L1 Y from negative W and BF16 U, without a consumer AIV roundtrip')
    p.add_argument('--wu-global-vectors',action='store_true',help='all forty independent AIV workers feed the complete Cube-Y pipeline')
    p.add_argument('--wu-score-ahead',action='store_true',help='compute next producer score before current W/U operand wait; safe serial fallback if P>=4H')
    p.add_argument('--wu-score-distance',type=int,choices=range(1,7),default=1,help='score lookahead queue, capped by the actual four-slot free dependency')
    p.add_argument('--wu-score-opportunistic',action='store_true',help='future score only when its real factor epoch is ready; do not block current W/U on a future lease')
    p.add_argument('--cu-parallel',action='store_true',help='complete H4 three-sequence long/short two-stream recurrence; original Native math')
    p.add_argument('--cu-pair-parallel',action='store_true',help='complete H8 three-sequence eight long and four paired-head short streams')
    p.add_argument('--cu-av-roles',action='store_true',help='complete H8 cu sixteen state streams with32 independent S0 AV and8 Corr AV')
    p.add_argument('--cu-av-ahead',action='store_true',help='complete AV-role forward with opportunistic two-job S0 lookahead')
    p.add_argument('--cu-av-score-early',action='store_true',help='complete AV lookahead forward; release real score input before projection factors')
    p.add_argument('--dense-av-roles',action='store_true',help='complete H8 dense single-band forward with32 S0 and8 Corr AV')
    p.add_argument('--cu-cube-corr',action='store_true',help='complete H8 cu Cube-generated Corr from online BF16 beta operands;40 S0 AV')
    p.add_argument('--dense-cube-corr',action='store_true',help='complete H8 dense Cube-generated Corr and40 S0 AV')
    p.add_argument('--native-slots8',action='store_true',help='complete original Native H4 dense pipeline with eight GM credit slots')
    p.add_argument('--h4-cube-corr',action='store_true',help='complete H4 dense eight-slot Cube Corr with40 S0 AV and2/4 value bands')
    a=p.parse_args();home=Path(os.environ['ASCEND_HOME_PATH']);a.output.mkdir(parents=True,exist_ok=True)
    if a.dense_cube_corr:a.dense_av_roles=True
    if a.cu_cube_corr:a.cu_av_score_early=True
    if a.cu_av_score_early:a.cu_av_ahead=True
    if a.cu_av_ahead:
        if a.trace:p.error('cu-av-ahead trace is not implemented')
        a.cu_av_roles=True
    if a.value_bands==4 and not a.h4_cube_corr:p.error('four value bands are implemented only by h4-cube-corr')
    if a.h4_cube_corr and (a.value_bands not in (2,4) or a.native_slots8 or a.wu_gamma or a.cu_parallel or a.cu_pair_parallel or a.cu_av_roles or a.dense_av_roles or a.head_group!=1 or a.dynamic_consumers or a.trace or a.v_batch or a.merged_ready or a.pack_v or a.single_free or not a.y_full_fix or not a.packed_gamma):p.error('h4-cube-corr requires two/four bands, packed-gamma/y-full-fix and its independent supply schedule')
    if a.native_slots8 and (a.wu_gamma or a.cu_parallel or a.cu_pair_parallel or a.cu_av_roles or a.dense_av_roles or a.head_group!=1 or a.dynamic_consumers or a.trace or a.pack_v or not a.y_full_fix or not a.packed_gamma):p.error('native-slots8 requires original Native single-head schedule, packed-gamma/y-full-fix and separate unmodified controls')
    if a.gate_preindex and (not a.gate_input_batch or not a.packed_gamma or a.head_group!=1 or a.dynamic_consumers or a.wu_gamma or a.cu_parallel or a.cu_pair_parallel or a.cu_av_roles or a.dense_av_roles):p.error('gate-preindex requires original Native fixed owner schedule, packed Gamma and gate-input-batch')
    if a.dense_av_roles and (a.trace or a.wu_gamma or a.cu_av_roles or a.cu_parallel or a.cu_pair_parallel or a.value_bands!=1 or a.head_group!=1 or a.dynamic_consumers or a.v_batch or a.merged_ready or a.pack_v or a.single_free or not a.y_full_fix or not a.packed_gamma):p.error('dense-av-roles requires original single-band Native and separate unmodified controls')
    if a.head_group==2 and (a.trace or a.v_batch or a.merged_ready or a.pack_v or a.single_free or not a.y_full_fix or not a.packed_gamma):
        p.error('head-group2 requires packed-gamma and y-full-fix; trace/v-batch/merged-ready are separate unsupported controls')
    if a.pair_wavefront and a.head_group!=2:p.error('pair-wavefront requires head-group2')
    if a.dynamic_opportunistic and not a.dynamic_consumers:p.error('dynamic-opportunistic requires dynamic-consumers')
    if a.wu_early_project and not a.wu_gamma:p.error('wu-early-project requires wu-gamma')
    if a.wu_m_beta and not a.wu_gamma:p.error('wu-m-beta requires wu-gamma')
    if a.wu_prune_ready and not a.wu_gamma:p.error('wu-prune-ready requires wu-gamma')
    if a.wu_cube_y and (not a.wu_gamma or not a.wu_m_beta or not a.wu_prune_ready or a.wu_early_project or a.trace):
        p.error('wu-cube-y requires W/U+M-beta+prune-ready; early/trace are separate unsupported controls')
    if a.wu_global_vectors and not a.wu_cube_y:p.error('wu-global-vectors requires the complete wu-cube-y path')
    if a.wu_score_ahead and not a.wu_global_vectors:p.error('wu-score-ahead requires wu-global-vectors')
    if a.wu_score_distance!=1 and not a.wu_score_ahead:p.error('nondefault wu-score-distance requires wu-score-ahead')
    if a.wu_score_opportunistic and not a.wu_score_ahead:p.error('wu-score-opportunistic requires wu-score-ahead')
    if sum((a.cu_parallel,a.cu_pair_parallel,a.cu_av_roles))>1:p.error('select only one cu parallel family')
    if (a.cu_parallel or a.cu_pair_parallel or a.cu_av_roles) and (a.wu_gamma or a.head_group!=1 or a.value_bands!=1 or (a.trace and not (a.cu_pair_parallel or a.cu_av_roles)) or a.dynamic_consumers or a.v_batch or a.merged_ready or a.pack_v or a.single_free or not a.y_full_fix or not a.packed_gamma):
        p.error('cu-parallel requires original single-band Native, packed-gamma/y-full-fix and unmodified scheduling controls')
    if a.wu_gamma and (a.head_group!=1 or a.value_bands!=1 and not a.wu_cube_y or a.dynamic_consumers or a.v_batch or a.merged_ready or a.pack_v or a.single_free or not a.y_full_fix or not a.packed_gamma):
        p.error('W/U+Gamma requires packed-gamma/y-full-fix, single head/band and unmodified scheduling controls')
    if a.dynamic_consumers and (a.head_group!=1 or a.trace or a.v_batch or a.merged_ready or a.pack_v or a.single_free or not a.y_full_fix or not a.packed_gamma):
        p.error('dynamic schedule requires packed-gamma/y-full-fix and separate unmodified producer controls')
    if a.variant_tag and not re.fullmatch('[a-z0-9_]+',a.variant_tag):p.error('variant-tag must use lowercase letters, digits or underscore')
    source='tests/compile/chunk_kda_c32_native_pair.cpp' if a.head_group==2 else 'tests/compile/chunk_kda_c32_native_resident.cpp'
    if a.dynamic_consumers:source='tests/compile/chunk_kda_c32_native_dynamic.cpp'
    if a.wu_gamma:source='tests/compile/chunk_kda_c32_native_wu_resident.cpp'
    if a.wu_global_vectors:source='tests/compile/chunk_kda_c32_global_wu.cpp'
    if a.wu_score_ahead:source='tests/compile/chunk_kda_c32_global_wu_ahead.cpp'
    if a.cu_parallel:source='tests/compile/chunk_kda_c32_native_cu_parallel.cpp'
    if a.cu_pair_parallel:source='tests/compile/chunk_kda_c32_native_cu_pair_parallel.cpp'
    if a.cu_av_roles:source='tests/compile/chunk_kda_c32_native_cu_av_roles.cpp'
    if a.cu_av_ahead:source='tests/compile/chunk_kda_c32_native_cu_av_ahead.cpp'
    if a.cu_av_score_early:source='tests/compile/chunk_kda_c32_native_cu_av_early.cpp'
    if a.dense_av_roles:source='tests/compile/chunk_kda_c32_native_dense_av_roles.cpp'
    if a.cu_cube_corr:source='tests/compile/chunk_kda_c32_native_cu_cube_corr.cpp'
    if a.dense_cube_corr:source='tests/compile/chunk_kda_c32_native_dense_cube_corr.cpp'
    if a.native_slots8:source='tests/compile/chunk_kda_c32_native_slots8.cpp'
    if a.h4_cube_corr:source='tests/compile/chunk_kda_c32_native_h4_cube_corr.cpp'
    if a.score_service_trace:
        if not a.trace or a.value_bands!=2 or source!='tests/compile/chunk_kda_c32_native_resident.cpp':p.error('score-service-trace requires original Native B2, trace and unmodified scheduling')
        source='tests/compile/chunk_kda_c32_native_score_service.cpp'
    cases={c['key']:c for c in read_cases()['cases'] if a.case in ('all',c['id'])}
    if not cases:p.error('unknown H4/H8 case')
    if a.score_service_trace and any(c['heads']!=8 or c['varlen'] for c in cases.values()):p.error('score-service-trace is an H8 dense P4/C16 observer only')
    if a.native_slots8 and any(c['heads']!=4 or c['varlen'] for c in cases.values()):p.error('native-slots8 prototype is H4 dense only')
    if a.h4_cube_corr and any(c['heads']!=4 or c['varlen'] for c in cases.values()):p.error('h4-cube-corr prototype is H4 dense only')
    if a.dense_av_roles and any(c['heads']!=8 or c['varlen'] for c in cases.values()):p.error('dense-av-roles prototype is H8 dense only')
    if a.cu_parallel and any(c['heads']!=4 or not c['varlen'] for c in cases.values()):p.error('cu-parallel is H4 three-sequence only')
    if a.cu_pair_parallel and any(c['heads']!=8 or not c['varlen'] for c in cases.values()):p.error('cu-pair-parallel is H8 three-sequence only')
    if a.cu_av_roles and any(c['heads']!=8 or not c['varlen'] for c in cases.values()):p.error('cu-av-roles is H8 three-sequence only')
    if a.dynamic_consumers and any(not 0<a.dynamic_consumers<c['heads']*a.value_bands for c in cases.values()):
        p.error('dynamic consumers must be positive and strictly fewer than logical heads')
    if a.head_group==2 and any(c['varlen'] for c in cases.values()):p.error('two-head prototype is dense only; varlen is supported by head-group1')
    rows=[]
    for key,case in cases.items():
        entry='chunk_kda_c32_native_resident_'+key+(f'_vb{a.value_bands}' if a.value_bands!=1 else '')
        if a.y_full_fix:entry+='_yfull'
        if a.trace:entry+='_trace'
        if a.packed_gamma:entry+='_gp'
        if a.v_batch:entry+='_vread'
        if a.merged_ready:entry+='_join'
        if a.head_group!=1:entry+=f'_hg{a.head_group}'
        if a.pair_wavefront:entry+='_wf'
        if a.pack_v:entry+='_vp'
        if a.variant_tag:entry+='_'+a.variant_tag
        if a.single_free:entry+='_sf'
        if a.prepare_batch!='route':entry+='_pb_'+a.prepare_batch
        if a.dynamic_consumers:entry+=f'_dc{a.dynamic_consumers}'
        if a.dynamic_opportunistic:entry+='_opp'
        if a.wu_gamma:entry+='_wu'
        if a.wu_early_project:entry+='_early'
        if a.wu_m_beta:entry+='_mbeta'
        if a.wu_prune_ready:entry+='_ready'
        if a.wu_cube_y:entry+='_cy'
        if a.wu_global_vectors:entry+='_av40'
        if a.wu_score_ahead:entry+='_sa'
        if a.wu_score_distance!=1:entry+=f'_sd{a.wu_score_distance}'
        if a.wu_score_opportunistic:entry+='_sopp'
        if a.cu_parallel:entry+='_cu8'
        if a.cu_pair_parallel:entry+='_cu12'
        if a.cu_av_roles:entry+='_cuav32'
        if a.cu_av_ahead:entry+='_ahead'
        if a.cu_av_score_early:entry+='_early'
        if a.dense_av_roles:entry+='_denseav32'
        if a.cu_cube_corr:entry+='_cube_corr'
        if a.dense_cube_corr:entry+='_cube_corr'
        if a.native_slots8:entry+='_slots8'
        if a.h4_cube_corr:entry+='_h4cube'
        options=dict(build_options(case),NATIVE_ENTRY=entry,KDA_NATIVE_VALUE_BANDS=a.value_bands,KDA_C32_Y_FULL_FIX=a.y_full_fix,KDA_NATIVE_TRACE=a.trace)
        options['KDA_NATIVE_PACKED_GAMMA']=a.packed_gamma
        options['KDA_NATIVE_V_BATCH']=a.v_batch
        options['KDA_NATIVE_MERGED_READY']=a.merged_ready
        options['KDA_NATIVE_PAIR_WAVEFRONT']=a.pair_wavefront
        options['KDA_NATIVE_PACK_V']=a.pack_v
        options['KDA_NATIVE_SINGLE_FREE']=a.single_free
        if a.gate_input_batch:options['KDA_C32_GATE_INPUT_BATCH']=True
        if a.gate_preindex:options['KDA_NATIVE_GATE_PREINDEX']=True
        if a.gate_prefix_repeat_scan:options['KDA_C32_GATE_PREFIX_REPEAT_SCAN']=True
        if a.dynamic_consumers:
            options['KDA_NATIVE_DYNAMIC_CONSUMERS']=a.dynamic_consumers
            options['KDA_NATIVE_DYNAMIC_HEADS']=case['heads']
            options['KDA_NATIVE_DYNAMIC_OPPORTUNISTIC']=a.dynamic_opportunistic
        if a.prepare_batch!='route':
            options['KDA_C32_PREPARE_QK_BATCH']=a.prepare_batch=='on'
            options['KDA_C32_FACTOR_SUB_BATCH']=a.prepare_batch=='on'
        if a.wu_gamma:
            if options['KDA_C32_SCORE_ORDER']==2:p.error('W/U producer has its own Solve publication; score-order2 is unsupported')
            options['KDA_D_BRIDGE_BF16']=False
            options['KDA_WU_BETA_BATCH']=True
            options['KDA_NATIVE_WU_EARLY_PROJECT']=a.wu_early_project
            options['KDA_NATIVE_WU_M_BETA']=a.wu_m_beta
            options['KDA_NATIVE_WU_PRUNE_READY']=a.wu_prune_ready
            options['KDA_NATIVE_WU_CUBE_Y']=a.wu_cube_y
        if a.wu_score_ahead:options['KDA_GLOBAL_WU_SCORE_DISTANCE']=a.wu_score_distance
        if a.wu_score_opportunistic:options['KDA_GLOBAL_WU_SCORE_OPPORTUNISTIC']=True
        cmd=['bisheng','-xcce','-std=c++17','-O2','--cce-aicore-arch=dav-c220','--cce-aicore-only']
        cmd+=['-I'+str(home/x) for x in ('asc','asc/include','asc/include/basic_api','aarch64-linux/ascendc/include/highlevel_api')]
        cmd+=[f'-D{k}={str(v).lower() if isinstance(v,bool) else v}' for k,v in options.items()]
        target=a.output/(key+'.o');cmd+=['-c',source,'-o',str(target)]
        with target.with_suffix('.log').open('w') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
        rows.append(dict(key=key,entry=entry,file=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),command=cmd))
    # Include .inc dependencies as well as headers, fixing older builders' omission.
    paths=list((ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22').glob('*.h'))
    paths+=list((ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22').glob('*.inc'))
    paths+=[ROOT/source,Path(__file__).resolve()]
    if a.score_service_trace:paths.append(ROOT/'tests/compile/chunk_kda_c32_native_resident.cpp')
    for source in paths:
        dest=a.output/'sources'/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    receipt=dict(objects=rows,family='native_cu_av_ahead' if a.cu_av_ahead else 'native_cu_av_roles' if a.cu_av_roles else 'native_cu_pair_parallel' if a.cu_pair_parallel else 'native_cu_parallel' if a.cu_parallel else 'global_wu_cube_y' if a.wu_global_vectors else 'native_wu_cube_y' if a.wu_cube_y else 'native_wu_gamma' if a.wu_gamma else 'native_resident',native_resident=True,cu_parallel=a.cu_parallel or a.cu_pair_parallel or a.cu_av_roles,cu_pair_parallel=a.cu_pair_parallel,cu_av_roles=a.cu_av_roles,cu_av_ahead=a.cu_av_ahead,wu_gamma=a.wu_gamma,wu_early_project=a.wu_early_project,wu_m_beta=a.wu_m_beta,wu_prune_ready=a.wu_prune_ready,wu_cube_y=a.wu_cube_y,wu_global_vectors=a.wu_global_vectors,wu_score_ahead=a.wu_score_ahead,wu_score_distance=a.wu_score_distance,wu_score_opportunistic=a.wu_score_opportunistic,math_changed=True,blocks=20,
        trace_enabled=a.trace,matrix_add=False,rank_update=False,pool=True,value_bands=a.value_bands,y_full_fix=a.y_full_fix,packed_gamma=a.packed_gamma,v_batch=a.v_batch,merged_ready=a.merged_ready,head_group=a.head_group,pair_wavefront=a.pair_wavefront,pack_v=a.pack_v,native_varlen_supported=a.head_group==1,variant_tag=a.variant_tag,single_free=a.single_free,prepare_batch=a.prepare_batch,
        pool_layout=dict(slot_bytes=(204 if a.wu_gamma else 180)*1024,head_bytes=4*(205 if a.wu_gamma else 181)*1024,consumer_scratch_bytes=180*1024,flags_bytes_per_head=3648*a.value_bands+512,identity_bytes=(34 if a.wu_cube_y else 32)*1024),
        dynamic_consumers=a.dynamic_consumers,dynamic_opportunistic=a.dynamic_opportunistic,state_transfer_epoch_bytes_per_logical_head=128 if a.dynamic_consumers else 0,
        products_offset=None,product_bytes=dict(bf16=0,dual=None),
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        sources={x.relative_to(ROOT).as_posix():hashlib.sha256(x.read_bytes()).hexdigest() for x in paths})
    if a.cu_parallel or a.cu_pair_parallel or a.cu_av_roles:
        tasks,consumers=(24,16) if a.cu_av_roles else (24,12) if a.cu_pair_parallel else (12,8)
        receipt['pool_layout'].update(tasks=tasks,consumers=consumers)
        receipt['workspace_bytes']=tasks*4*181*1024+consumers*180*1024+tasks*(3648+512)+32*1024
        if a.cu_av_roles:
            receipt['pool_layout']['ready_epoch_bytes']=2*16*128
            receipt['workspace_bytes']+=2*16*128
            receipt['roles']=dict(score_aic=4,state_aic=16,s0_aiv=32,corr_aiv=8)
    if a.cu_av_score_early:
        receipt.update(family='native_cu_av_score_early',cu_av_score_early=True,score_ready='FactorOdd after both real score halves MTE3_S; FactorEven remains all projection/metadata')
    receipt['gate_input_batch']=a.gate_input_batch
    receipt['score_service_trace']=a.score_service_trace
    receipt['gate_preindex']=a.gate_preindex
    receipt['gate_prefix_repeat_scan']=a.gate_prefix_repeat_scan
    if a.dense_av_roles:
        receipt.update(family='native_dense_av_roles',dense_av_roles=True,roles=dict(score_aic=12,state_aic=8,s0_aiv=32,corr_aiv=8))
        receipt['pool_layout']['ready_epoch_bytes']=2048
        receipt['workspace_bytes']=8*4*181*1024+8*180*1024+8*(3648+512)+32*1024+2048
    if a.cu_cube_corr:
        receipt.update(family='native_cu_cube_corr',cu_cube_corr=True,roles=dict(score_aic=4,state_aic=16,s0_aiv=40,corr_aiv=0))
        receipt['pool_layout']['cube_corr_identity_bytes']=2048
        receipt['workspace_bytes']+=2048
    if a.dense_cube_corr:
        receipt.update(family='native_dense_cube_corr',dense_cube_corr=True,roles=dict(score_aic=12,state_aic=8,s0_aiv=40,corr_aiv=0))
        receipt['pool_layout']['cube_corr_identity_bytes']=2048
        receipt['workspace_bytes']+=2048
    if a.native_slots8:
        receipt.update(family='native_slots8',native_slots8=True)
        receipt['pool_layout'].update(slots=8,head_bytes=8*181*1024,flags_bytes_per_head=7232*a.value_bands+1024)
        receipt['workspace_bytes']=4*(8*181*1024+(180*1024+7232)*a.value_bands+1024)+32*1024
    if a.h4_cube_corr:
        receipt.update(family='native_h4_cube_corr',h4_cube_corr=True,roles=dict(score_aic=20-4*a.value_bands,state_aic=4*a.value_bands,s0_aiv=40,corr_aiv=0),free_protocol='one AIC-owned epoch per head/value band after its final record MTE2; all bands joined before reuse')
        receipt['pool_layout'].update(slots=8,head_bytes=8*181*1024,flags_bytes_per_head=7232*a.value_bands+1024,cube_corr_identity_bytes=2048)
        receipt['workspace_bytes']=4*(8*181*1024+(180*1024+7232)*a.value_bands+1024)+34*1024
    (a.output/'map-build.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(receipt=str(a.output/'map-build.json'),objects=len(rows))))
if __name__=='__main__':main()
