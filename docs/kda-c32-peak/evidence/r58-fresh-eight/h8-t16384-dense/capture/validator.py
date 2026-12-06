#!/usr/bin/env python3
"""Private complete online state-map FULL check. Original input/FP64/mixed contract."""
import argparse
import ctypes as ct
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
import sys
import time
from selected_contract import ROOT,read_cases,tiling_words

GROUPS=20;FACTOR_BYTES=29*1024
PREPARE_BYTES=GROUPS*4*181*1024+128+(9*32+12*128)*GROUPS*2
BASE_PRODUCTS_OFFSET=PREPARE_BYTES+GROUPS*180*1024
VALIDATOR_SOURCE=Path(__file__).read_bytes()
VALIDATOR_SHA256=hashlib.sha256(VALIDATOR_SOURCE).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",type=Path,required=True)
    p.add_argument("--baseline-build",type=Path,required=True)
    p.add_argument("--reference-map-build",type=Path,help="optional same-context complete state-map timing reference")
    p.add_argument('--reverse-bracket',action='store_true',help='candidate/reference/candidate timing order; correctness unchanged')
    p.add_argument("--expect-reference-uint8",action="store_true",help="require unchanged arithmetic to match reference output and state exactly")
    p.add_argument("--case",default="h4-t16384-dense")
    p.add_argument("--dual",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--skip-fp64",action="store_true")
    p.add_argument("--weak",action="store_true",help="extra stress only, never substitute a model row")
    p.add_argument("--repeat",type=int,default=5)
    p.add_argument("--card",type=int,default=6)
    p.add_argument("--chip",type=int,default=0)
    p.add_argument("--c64",action="store_true")
    p.add_argument("--diagnostic-tokens",type=int,help="extra dense boundary, never a model row")
    p.add_argument('--diagnostic-cu',help='extra three-sequence boundary only; comma-separated token offsets, requires diagnostic-tokens')
    p.add_argument("--dump-context",type=Path,help="untimed real-factor/math diagnosis only")
    p.add_argument("--wait-idle-seconds",type=int,default=0)
    p.add_argument("--clean-idle-seconds",type=float,default=0.,help="observed idle interval after imports, before opening a context")
    p.add_argument("--host-poison",action="store_true",help="copy identical poison bytes from CPU to avoid AICPU Fill dependency; outside kernel timing")
    p.add_argument("--op-timeout-ms",type=int,default=30000,help="private process execution timeout, not a device/service reset")
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'validator.py').write_bytes(VALIDATOR_SOURCE)
    assert not a.expect_reference_uint8 or a.reference_map_build
    selector=os.getenv("ASCEND_RT_VISIBLE_DEVICES","")
    assert re.fullmatch(r"\d+",selector) and 0<=int(selector)<16,"select one physical A3 chip"
    assert int(selector)==2*a.card+a.chip,"physical selector and occupancy guard must name the same chip"
    check=subprocess.run(["npu-smi","info","-t","proc-mem","-i",str(a.card),"-c",str(a.chip)],capture_output=True,text=True,check=True)
    assert a.wait_idle_seconds or not re.search(r"Process id:\s*\d+",check.stdout),"target chip occupied; context not opened"
    import torch
    import torch_npu
    # Imports can take seconds while another user starts a job.
    idle_start=time.monotonic();last_foreign=None;clean_since=None
    while True:
        check=subprocess.run(["npu-smi","info","-t","proc-mem","-i",str(a.card),"-c",str(a.chip)],capture_output=True,text=True,check=True)
        now=time.monotonic();occupied=bool(re.search(r"Process id:\s*\d+",check.stdout))
        if occupied:last_foreign=now;clean_since=None
        elif clean_since is None:clean_since=now
        if not occupied and now-clean_since>=a.clean_idle_seconds and (last_foreign is None or now-last_foreign>2):break
        if (occupied and not a.wait_idle_seconds) or (a.wait_idle_seconds and now-idle_start>a.wait_idle_seconds):
            raise RuntimeError("target chip occupied after imports; no NPU context opened")
        time.sleep(.5)
    torch.set_num_threads(1);torch.npu.set_device(0)
    assert torch.npu.get_device_name(0)=="Ascend910_9362"
    case=next(c for c in read_cases()["cases"] if c["id"]==a.case)
    receipt=json.loads((a.build/'map-build.json').read_text())
    assert case['heads'] in (4,8) and (not case['varlen'] or receipt.get('native_varlen_supported',False)),"varlen requires the complete native cu path"
    custom_cu=None
    if a.diagnostic_cu:
        assert case['varlen'] and a.diagnostic_tokens,'custom cu requires an explicitly diagnostic varlen size'
        custom_cu=[int(x) for x in a.diagnostic_cu.split(',')]
        assert len(custom_cu)==4 and custom_cu[0]==0 and custom_cu[-1]==a.diagnostic_tokens
        assert all(x%32==0 for x in custom_cu) and all(x<y for x,y in zip(custom_cu,custom_cu[1:]))
    if a.diagnostic_tokens:
        assert (not case['varlen'] or custom_cu) and a.diagnostic_tokens>0 and a.diagnostic_tokens%32==0
        case=dict(case,tokens=a.diagnostic_tokens)
    h,t=case["heads"],case["tokens"];n=t//32
    receipt=json.loads((a.build/'map-build.json').read_text());matrix_add=receipt.get('matrix_add',False);rank_update=receipt.get('rank_update',False);pool=receipt.get('pool',False)
    native=receipt.get('native_resident',False)
    assert not(rank_update and a.dual),'rank representation has no dual variant'
    PRODUCTS_OFFSET=0 if pool else receipt['products_offset']
    if not pool:assert PRODUCTS_OFFSET==BASE_PRODUCTS_OFFSET+(32768 if matrix_add or rank_update else 0)
    product_bytes=0 if native else (96 if rank_update else (120 if a.dual else 88) if matrix_add else (152 if a.dual else 120))*1024
    assert product_bytes==receipt['product_bytes']['dual' if a.dual else 'bf16']
    products_end=PRODUCTS_OFFSET+n*h*product_bytes
    WORKSPACE=products_end+GROUPS*128
    if pool:
        value_bands=receipt.get('value_bands',1);assert value_bands in (1,2) or value_bands==4 and receipt.get('h4_cube_corr')
        assert (rank_update or native) and not matrix_add and (native or not receipt.get('trace_enabled'))
        if native:
            assert not a.dual
            wu_gamma=receipt.get('wu_gamma',False)
            wu_cube_y=receipt.get('wu_cube_y',False)
            assert not wu_gamma or value_bands==1 or wu_cube_y
            assert not wu_cube_y or (wu_gamma and receipt.get('wu_m_beta') and not receipt.get('trace_enabled'))
            expected_layout=dict(slot_bytes=(204 if wu_gamma else 180)*1024,head_bytes=4*(205 if wu_gamma else 181)*1024,consumer_scratch_bytes=180*1024,flags_bytes_per_head=3648*value_bands+512,identity_bytes=(34 if wu_cube_y else 32)*1024)
            if receipt.get('native_slots8') or receipt.get('h4_cube_corr') or receipt.get('native_h8_slots8') or receipt.get('h8_cube_corr'):
                assert h==(8 if receipt.get('native_h8_slots8') or receipt.get('h8_cube_corr') else 4) and not case['varlen'] and not wu_gamma and not receipt.get('cu_parallel') and not receipt.get('trace_enabled')
                expected_layout.update(slots=8,head_bytes=8*181*1024,flags_bytes_per_head=7232*value_bands+1024)
                if receipt.get('h4_cube_corr') or receipt.get('h8_cube_corr'):
                    assert value_bands in (2,4) and receipt['roles']==dict(score_aic=20-h*value_bands,state_aic=h*value_bands,s0_aiv=40,corr_aiv=0)
                    expected_layout['cube_corr_identity_bytes']=2048
            if receipt.get('cu_parallel'):
                assert h in (4,8) and case['varlen'] and value_bands==1 and not wu_gamma
                expected_layout.update(tasks=3*h,consumers=16 if receipt.get('cu_av_roles') else 8 if h==4 else 12)
                if receipt.get('cu_av_roles'):
                    assert h==8 and receipt['roles']==dict(score_aic=4,state_aic=16,s0_aiv=40 if receipt.get('cu_cube_corr') else 32,corr_aiv=0 if receipt.get('cu_cube_corr') else 8)
                    expected_layout['ready_epoch_bytes']=4096
                    if receipt.get('cu_cube_corr'):expected_layout['cube_corr_identity_bytes']=2048
            if receipt.get('dense_av_roles'):
                assert h==8 and not case['varlen'] and value_bands==1 and not wu_gamma and not receipt.get('trace_enabled')
                assert receipt['roles']==dict(score_aic=12,state_aic=8,s0_aiv=40 if receipt.get('dense_cube_corr') else 32,corr_aiv=0 if receipt.get('dense_cube_corr') else 8)
                expected_layout['ready_epoch_bytes']=2048
                if receipt.get('dense_cube_corr'):expected_layout['cube_corr_identity_bytes']=2048
            assert receipt['pool_layout']==expected_layout
            WORKSPACE=h*(4*(205 if wu_gamma else 181)*1024+(180*1024+3648)*value_bands+512)+(34 if wu_cube_y else 32)*1024
            if receipt.get('native_slots8') or receipt.get('h4_cube_corr') or receipt.get('native_h8_slots8') or receipt.get('h8_cube_corr'):
                WORKSPACE=h*(8*181*1024+(180*1024+7232)*value_bands+1024)+32*1024+expected_layout.get('cube_corr_identity_bytes',0)
                assert receipt['workspace_bytes']==WORKSPACE
            if receipt.get('cu_parallel'):
                WORKSPACE=3*h*4*181*1024+expected_layout['consumers']*180*1024+3*h*(3648+512)+32*1024+expected_layout.get('ready_epoch_bytes',0)+expected_layout.get('cube_corr_identity_bytes',0)
                assert receipt['workspace_bytes']==WORKSPACE
            if receipt.get('dynamic_consumers'):
                assert receipt['state_transfer_epoch_bytes_per_logical_head']==128
                WORKSPACE+=h*value_bands*128
            if receipt.get('dense_av_roles'):
                WORKSPACE+=2048+expected_layout.get('cube_corr_identity_bytes',0)
                assert receipt['workspace_bytes']==WORKSPACE
            if receipt.get('trace_enabled'):WORKSPACE+=(60 if receipt.get('cu_av_roles') else 20)*1024
        else:
            assert receipt['pool_layout']==dict(slot_bytes=276*1024,head_bytes=4*277*1024,consumer_scratch_bytes=180*1024,flags_bytes_per_head=3648*value_bands,identity_bytes=32*1024)
            WORKSPACE=h*(4*277*1024+(180*1024+3648)*value_bands)+32*1024
    sequences=3 if case['varlen'] else 1
    config=[h,n,int(a.dual),0,1,sequences if native else 0]
    torch.manual_seed(20261201);shape=(1,t,h,128)
    def rand(shape,scale=1.,bias=0.,dtype=torch.float32):
        return (torch.randn(shape)*scale+bias).to(dtype).npu()
    q,k,v=[rand(shape,.05,dtype=torch.bfloat16) for _ in range(3)]
    g=rand(shape,1.25);beta=rand((1,t,h),.35,1.5)
    alog,dt=rand((h,),.12),rand((h*128,),1.65,-3.)
    words,cu,blocks,baseline_bytes=tiling_words(case,cu_override=custom_cu)
    initial=rand((sequences,h,128,128),.005)
    if a.weak:g-=8.
    x=[q,k,v,g,beta,alog,dt,initial]
    workspace=torch.empty(WORKSPACE,dtype=torch.uint8,device="npu")
    factors=torch.empty(128 if pool else n*h*FACTOR_BYTES,dtype=torch.uint8,device="npu")
    out=torch.empty(shape,dtype=torch.bfloat16,device="npu")
    final=torch.empty((sequences,h,128,128),device="npu")
    assert len(cu)==sequences+1 and all(x%32==0 for x in cu)
    cu_device=torch.tensor(cu,dtype=torch.int64).npu()
    cfg=torch.tensor(config,dtype=torch.uint64).view(torch.uint8).npu()
    base_ws=torch.empty(baseline_bytes,dtype=torch.uint8,device="npu")
    tiling=torch.tensor(words,dtype=torch.uint64).view(torch.uint8).npu()
    base_out=torch.empty_like(out);base_final=torch.empty_like(final)
    lib=ct.CDLL(str(a.baseline_build/"libreplay_acl.so"))
    baseline_receipt=json.loads((a.baseline_build/"selected-build.json").read_text())
    assert hashlib.sha256((a.baseline_build/"libreplay_acl.so").read_bytes()).hexdigest()==baseline_receipt["shim"]["sha256"]
    lib.replay_load.argtypes=[ct.c_char_p,ct.c_char_p,ct.POINTER(ct.c_void_p),ct.POINTER(ct.c_void_p)]
    lib.replay_launch_sync.argtypes=[ct.c_void_p,ct.c_uint32,ct.c_void_p,ct.POINTER(ct.c_void_p)]
    acl=ct.CDLL("libascendcl.so");sync=ct.c_void_p()
    acl.aclrtSetOpExecuteTimeOutWithMs.argtypes=[ct.c_uint32]
    assert acl.aclrtSetOpExecuteTimeOutWithMs(a.op_timeout_ms)==0
    acl.aclrtGetHardwareSyncAddr.argtypes=[ct.POINTER(ct.c_void_p)]
    assert acl.aclrtGetHardwareSyncAddr(ct.byref(sync))==0
    handles=[]
    def load(root,manifest):
        item=next(z for z in json.loads((root/manifest).read_text())["objects"] if z["key"]==case["key"] and z.get("mode","full")=="full")
        path=root/item["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item["sha256"]
        binary,fn=ct.c_void_p(),ct.c_void_p()
        assert lib.replay_load(str(path).encode(),item["entry"].encode(),ct.byref(binary),ct.byref(fn))==0
        handles.append(binary)
        return fn,item
    candidate,identity=load(a.build,"map-build.json")
    baseline,base_identity=load(a.baseline_build,"selected-build.json")
    args=(ct.c_void_p*14)(*[z.data_ptr() for z in [*x,workspace,out,final,cfg,cu_device if native and receipt.get('native_varlen_supported') else factors]],sync.value)
    base_args=(ct.c_void_p*14)(*[z.data_ptr() for z in [*x,base_ws,base_out,base_final,tiling,factors]],sync.value)
    def launch(fn,args,count):
        torch.npu.synchronize();start=time.monotonic()
        err=lib.replay_launch_sync(fn,count,torch.npu.current_stream().npu_stream,args)
        assert err==0,err
        torch.npu.synchronize()
        return (time.monotonic()-start)*1e6
    def equal(x,y):return torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    def snapshot():
        return final.cpu().clone()
    snapshots=[]
    def fill(tensor,value):
        if a.host_poison:tensor.copy_(torch.full(tuple(tensor.shape),value,dtype=tensor.dtype,device='cpu'))
        else:tensor.fill_(value)
    correctness_begin=time.monotonic()
    for poison in (0xa5,0x5a):
        fill(workspace,poison);fill(factors,poison);fill(out,float("nan"));fill(final,float("nan"))
        launch(candidate,args,GROUPS)
        snapshots.append((out.cpu().clone(),snapshot()))
    correctness_end=time.monotonic()
    def capture_products():
        if native:return dict(native_resident=True,cu_parallel=receipt.get('cu_parallel',False),cu_av_roles=receipt.get('cu_av_roles',False),cu_cube_corr=receipt.get('cu_cube_corr',False),cube_corr=receipt.get('cu_cube_corr',False) or receipt.get('dense_cube_corr',False) or receipt.get('h4_cube_corr',False) or receipt.get('h8_cube_corr',False),wu_gamma=receipt.get('wu_gamma',False),wu_m_beta=receipt.get('wu_m_beta',False),wu_cube_y=receipt.get('wu_cube_y',False),packed_gamma=receipt.get('packed_gamma',False),pack_v=receipt.get('pack_v',False),cu_seqlens=cu if case['varlen'] else None,pool_workspace=workspace.cpu(),pool_layout=receipt['pool_layout'],capture_scope='actual final resident slots; native Gamma/M/A, no rank products')
        if not pool:return dict(factors=factors.cpu(),products=workspace[PRODUCTS_OFFSET:products_end].cpu())
        # CPU layout normalization of final resident NPU slots, after FULL.
        raw=workspace.cpu();jobs=list(range(max(0,n-4)*h,n*h));ff=[];pp=[]
        for job in jobs:
            chunk,head=divmod(job,h);slot=chunk%4;begin=head*4*277*1024+slot*276*1024
            meta=head*4*277*1024+4*276*1024+slot*1024
            item=torch.zeros(FACTOR_BYTES,dtype=torch.uint8)
            item[:28*1024]=raw[begin+24*1024:begin+52*1024]
            item[28*1024:28*1024+640]=raw[meta:meta+640]
            ff.append(item);pp.append(raw[begin+180*1024:begin+276*1024].clone())
        return dict(factors=torch.stack(ff).reshape(-1),products=torch.stack(pp).reshape(-1),factor_jobs=jobs,
            pool_workspace=raw,pool_layout=receipt['pool_layout'],capture_scope='final resident slots after complete online FULL; CPU layout normalization only')
    stable=all(equal(x,y) for x,y in zip(*snapshots))
    if not stable:
        failure=dict(scope='private FULL poison failure; no accepted precision or timing',loaded=identity,
            validator_sha256=VALIDATOR_SHA256,
            output_equal=equal(snapshots[0][0],snapshots[1][0]),state_equal=equal(snapshots[0][1],snapshots[1][1]),
            finite=[[bool(torch.isfinite(z).all()) for z in pair] for pair in snapshots])
        (a.output/'failure.json').write_text(json.dumps(failure,indent=2)+'\n')
        if a.dump_context:
            torch.save(dict(case=case,inputs=[z.cpu() for z in x],snapshots=snapshots,**capture_products(),product_bytes=product_bytes,
                dual=a.dual,matrix_add=matrix_add,rank_update=rank_update,pool=pool),a.dump_context)
        raise RuntimeError('poison instability; failure report saved')
    actual,state=snapshots[-1]
    assert torch.isfinite(actual).all() and torch.isfinite(state).all()
    launch(baseline,base_args,blocks)
    base_state=base_final.cpu()
    if case["quartet"]:
        ring=base_ws.cpu();parts=[]
        for head in range(h):
            begin=head*4*181*1024+(n-1)%4*180*1024+148*1024
            parts.append(ring[begin:begin+32768].view(torch.bfloat16).clone())
        base_state=torch.stack(parts).reshape(h,2,128,64).permute(0,2,1,3).contiguous().reshape(1,h,128,128).float()
    output_equal=equal(actual,base_out.cpu());state_equal=equal(state,base_state)
    if a.dump_context:
        a.dump_context.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(case=case,weak=a.weak,model_case=not (a.weak or a.diagnostic_tokens),diagnostic_tokens=a.diagnostic_tokens,inputs=[z.cpu() for z in x],
            baseline_output=base_out.cpu(),baseline_state=base_state,candidate_output=actual,candidate_state=state,
            product_bytes=product_bytes,dual=a.dual,matrix_add=matrix_add,rank_update=rank_update,pool=pool,**capture_products()),a.dump_context)
    result=dict(case=a.case,heads=h,tokens=t,diagnostic_tokens=a.diagnostic_tokens,weak=a.weak,loaded=identity,baseline=base_identity,
        physical_chip=int(selector),guard_card=a.card,guard_chip=a.chip,soc='Ascend910_9362',
        output_uint8_equal=output_equal,state_uint8_equal=state_equal,finite=True,poison_equal=True,
        workspace_bytes=WORKSPACE,factor_bytes=factors.numel(),product_bytes=product_bytes,dual=a.dual,matrix_add=matrix_add,rank_update=rank_update,pool=pool,native_resident=native,value_bands=receipt.get('value_bands',1),head_group=receipt.get('head_group',1))
    result.update(math_changed=True,model_case=not (a.weak or a.diagnostic_tokens),wu_gamma=receipt.get('wu_gamma',False),wu_m_beta=receipt.get('wu_m_beta',False),wu_cube_y=receipt.get('wu_cube_y',False))
    result['correctness_windows']=[dict(begin_monotonic=correctness_begin,end_monotonic=correctness_end,scope='both candidate poison launches and their captured diagnostic state')]
    receipt=json.loads((a.build/"map-build.json").read_text())
    result['trace_enabled']=receipt.get('trace_enabled',False)
    if result['trace_enabled']:
        if native:
            rows=workspace[-20*1024:].cpu().view(torch.uint64).reshape(20,8,16)[:,:,0].tolist()
            producer_count=20-receipt['pool_layout']['consumers'] if receipt.get('cu_parallel') else 20-h*value_bands
            result['native_diagnostic_cycles']=[dict(group=i,role='producer' if i<producer_count else 'consumer',
                cube_total=r[0],vector_total=r[6:8],**(dict(vector_free_wait=r[4:6]) if i<producer_count else dict(cube_factor_wait=r[1],cube_gamma_wait=r[2],cube_solve_wait=r[3],cube_corr_retirement_wait=r[4]))) for i,r in enumerate(rows)]
            result['trace_scope']='diagnostic; Corr adds MTE2_S; no timing acceptance, no cross-core clock subtraction or addition of local elapsed'
            if receipt.get('cu_av_roles'):
                rows=workspace[-60*1024:].cpu().view(torch.uint64).reshape(60,8,16)[:,:,0].tolist()
                result['native_diagnostic_cycles']=[dict(group=i,role='score' if i<4 else 'state',total=r[0],factor_wait=r[1],**({} if i<4 else dict(gamma_wait=r[2],solve_wait=r[3],corr_wait=r[4]))) for i,r in enumerate(rows[:20])]
                for i,r in enumerate(rows[20:]):
                    group,lane=divmod(i,2);corr=4<=group<12 and lane==1
                    result['native_diagnostic_cycles'].append(dict(group=group,lane=lane,role='corr' if corr else 's0',total=r[0],**(dict(busy=r[1]) if corr else dict(free_wait=r[1],score_wait=r[2],prepare_elapsed=r[3],solve_elapsed=r[4]))))
                result['trace_scope']='diagnostic local elapsed of all 20 AIC and40 AIV roles; actual scalar DMA/FIX retirements; no Task speed acceptance, cross-core subtraction or summed hard bounds'
            if receipt.get('wu_gamma'):
                result['native_diagnostic_cycles']=[dict(group=i,role='producer' if i<20-h else 'consumer',cube_total=r[0],vector_total=r[6:8],**(dict(cube_wu_input_wait=r[1],cube_wu_product_elapsed=r[2],cube_score_elapsed=r[3],vector_free_wait=r[4:6]) if i<20-h else dict(cube_products_wait=r[1],cube_gamma_wait=r[2],cube_redundant_solve_wait=r[3],cube_y_retirement_wait=r[4]))) for i,r in enumerate(rows)]
                result['trace_scope']='diagnostic only; true scalar retirements added around score/input waits and Y join; compare local elapsed only, no timing acceptance'
        else:
            rows=workspace[products_end:WORKSPACE].cpu().view(torch.uint32).reshape(GROUPS,32)[:,:4].tolist()
            result['phase_endpoint_cycles']=rows
            result['same_core_phase_cycles']=[[(r[i+1]-r[i])%2**32 for i in range(3)] for r in rows]
            result['phase_names']=['online_prepare','online_products','state_attention']
    result.update(validator_sha256=VALIDATOR_SHA256,
        poison_initialization='host copy; same bytes; outside timing' if a.host_poison else 'NPU Fill',
        runtime_config=dict(heads=h,chunks=n,dual=a.dual,initial=False,correctness_export=True,timing_export=False,sequences=sequences,cu_seqlens=cu if case['varlen'] else None),
        op_timeout_ms=a.op_timeout_ms)
    if a.reference_map_build:
        reference,reference_identity=load(a.reference_map_build,'map-build.json')
        rr=json.loads((a.reference_map_build/'map-build.json').read_text())
        assert not case['varlen'] or rr.get('native_varlen_supported',False),'varlen reference must implement cu resets'
        ref_bytes=h*(4*277*1024+(180*1024+3648)*rr.get('value_bands',1))+32*1024 if rr.get('pool') else rr['products_offset']+n*h*rr['product_bytes']['dual' if a.dual else 'bf16']+GROUPS*128
        if rr.get('native_resident'):ref_bytes=h*(4*(205 if rr.get('wu_gamma') else 181)*1024+(180*1024+3648)*rr.get('value_bands',1)+512)+(34 if rr.get('wu_cube_y') else 32)*1024
        if rr.get('native_slots8') or rr.get('h4_cube_corr') or rr.get('native_h8_slots8') or rr.get('h8_cube_corr'):
            ref_bytes=h*(8*181*1024+(180*1024+7232)*rr.get('value_bands',1)+1024)+32*1024+rr['pool_layout'].get('cube_corr_identity_bytes',0)
            assert rr['workspace_bytes']==ref_bytes
        if rr.get('cu_parallel'):
            ref_bytes=3*h*4*181*1024+rr['pool_layout']['consumers']*180*1024+3*h*(3648+512)+32*1024+rr['pool_layout'].get('ready_epoch_bytes',0)+rr['pool_layout'].get('cube_corr_identity_bytes',0)
            assert rr['workspace_bytes']==ref_bytes
        if rr.get('dense_av_roles'):ref_bytes+=rr['pool_layout']['ready_epoch_bytes']+rr['pool_layout'].get('cube_corr_identity_bytes',0)
        if rr.get('dynamic_consumers'):ref_bytes+=h*rr.get('value_bands',1)*128
        reference_ws=torch.empty(ref_bytes,dtype=torch.uint8,device='npu');reference_out=torch.empty_like(out);reference_final=torch.empty_like(final)
        reference_factors=torch.empty(128 if rr.get('pool') else n*h*FACTOR_BYTES,dtype=torch.uint8,device='npu')
        reference_args=(ct.c_void_p*14)(*[z.data_ptr() for z in [*x,reference_ws,reference_out,reference_final,cfg,cu_device if rr.get('native_varlen_supported') else reference_factors]],sync.value)
        fill(reference_ws,0x3c);fill(reference_out,float('nan'));fill(reference_final,float('nan'))
        launch(reference,reference_args,GROUPS)
        reference_actual=reference_out.cpu();assert torch.isfinite(reference_actual).all() and torch.isfinite(reference_final).all()
        result['reference_map_loaded']=reference_identity
        result['reference_output_uint8_equal']=equal(actual,reference_actual)
        result['reference_state_uint8_equal']=equal(state,reference_final.cpu())
        if a.expect_reference_uint8:assert result['reference_output_uint8_equal'] and result['reference_state_uint8_equal'],'reference uint8 mismatch'
    config[4]=0
    timing_config=torch.tensor(config,dtype=torch.uint64).view(torch.uint8).npu()
    args[11]=timing_config.data_ptr()
    measurement_begin=time.monotonic()
    timing_words,_,_,_=tiling_words(case,export_state=False,cu_override=custom_cu)
    timing_tiling=torch.tensor(timing_words,dtype=torch.uint64).view(torch.uint8).npu()
    base_args[11]=timing_tiling.data_ptr()
    result["timing_baseline_identity"]=base_identity
    if a.reference_map_build:
        baseline=reference;base_args=reference_args;base_args[11]=timing_config.data_ptr();blocks=GROUPS
        result['timing_baseline_identity']=reference_identity
    result['timing_order']='candidate/reference/candidate' if a.reverse_bracket else 'reference/candidate/reference'
    if a.reverse_bracket:
        for _ in range(2):launch(candidate,args,GROUPS)
        result['wall_us']=[launch(candidate,args,GROUPS) for _ in range(a.repeat)]
        for _ in range(2):launch(baseline,base_args,blocks)
        result['baseline_wall_us']=[launch(baseline,base_args,blocks) for _ in range(a.repeat)]
        for _ in range(2):launch(candidate,args,GROUPS)
        result['candidate_after_wall_us']=[launch(candidate,args,GROUPS) for _ in range(a.repeat)]
    else:
        for _ in range(2):launch(baseline,base_args,blocks)
        result["baseline_wall_us"]=[launch(baseline,base_args,blocks) for _ in range(a.repeat)]
        for _ in range(2):launch(candidate,args,GROUPS)
        result["wall_us"]=[launch(candidate,args,GROUPS) for _ in range(a.repeat)]
        for _ in range(2):launch(baseline,base_args,blocks)
        result["bracket_wall_us"]=[launch(baseline,base_args,blocks) for _ in range(a.repeat)]
    assert equal(actual,out.cpu()),"timing output differs"
    if a.c64:
        from fla_npu.ops.ascendc import chunk_kda_fwd
        def c64():
            return chunk_kda_fwd(q,k,v,g,beta,128**-.5,64,layout="BSND",initial_state=None,
                output_final_state=False,cu_seqlens=cu if case['varlen'] else None,chunk_indices=None,safe_gate=True,lower_bound=-5.,
                use_gate_in_kernel=True,A_log=alog,dt_bias=dt,disable_recompute=False,
                return_intermediate_states=False,state_v_first=False,epsilon=1e-6,
                use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,allow_neg_eigval=False,use_exp2=True)
        for _ in range(2):c64()
        torch.npu.synchronize()
        result["c64_wall_us"]=[]
        for _ in range(a.repeat):
            begin=time.monotonic();c64();torch.npu.synchronize()
            result["c64_wall_us"].append((time.monotonic()-begin)*1e6)
        import fla_npu
        mapped=set()
        for line in Path("/proc/self/maps").read_text().splitlines():
            path=line.split()[-1]
            if path.startswith("/") and any(x in path for x in ("fla_npu","libcust_","liboptiling")) and Path(path).is_file():mapped.add(path)
        result["c64_runtime_identity"]=dict(package=str(fla_npu.__file__),custom_opp=os.getenv("ASCEND_CUSTOM_OPP_PATH"),
            mapped_libraries={x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in sorted(mapped)})
    result["measurement_windows"]=[dict(begin_monotonic=measurement_begin,end_monotonic=time.monotonic(),scope="baseline brackets, candidate, warmups and C64")]
    result["precision_pass"]=None
    if not a.skip_fp64:
        sys.path[:0]=[str(ROOT/"tests/atk/chunk_kda_fwd"),str(ROOT/"tests")]
        from executor_chunk_kda_fwd import _PreparedInputs,_reference_impl
        from kda_mixed_tolerance import comparator
        prepared=_PreparedInputs(q=q.cpu().double(),k=k.cpu().double(),v=v.cpu().double(),g=g.cpu().double(),
            beta=beta.cpu().double(),A_log=alog.cpu().double(),dt_bias=dt.cpu().double(),initial_state=None,
            cu_seqlens=cu if case['varlen'] else None,chunk_indices=None,seed=20261201)
        spec=dict(layout="BSND",T=t,HV=h,K=128,chunk_size=32,scale=128**-.5,safe_gate=True,lower_bound=-5.,
            use_gate_in_kernel=True,use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,epsilon=1e-6,
            output_final_state=True,disable_recompute=False,return_intermediate_states=False,state_v_first=False)
        expected=_reference_impl(prepared,spec)
        compare,rule=comparator(ROOT/"tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json")
        result.update(mixed_rule=rule,output_mixed=compare(actual,expected[0],"attn_out"),
            state_mixed_auxiliary=compare(state,expected[1],"final_state_auxiliary"))
        error=actual.double()-expected[0].double()
        result["fp64_nrmse"]=float(error.square().mean().sqrt()/expected[0].double().square().mean().sqrt())
        result["precision_pass"]=result["output_mixed"]["result"]
        if a.reference_map_build:
            result['reference_output_mixed']=compare(reference_actual,expected[0],'reference_attn_out')
            result['precision_pass']=result['precision_pass'] and result['reference_output_mixed']['result']
    (a.output/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("case","output_uint8_equal","state_uint8_equal","precision_pass","dual","wall_us")}))
    if result["precision_pass"] is False:raise SystemExit(1)


if __name__=="__main__":
    try:main()
    except Exception as error:
        import traceback
        if '--output' in sys.argv:
            directory=Path(sys.argv[sys.argv.index('--output')+1]);directory.mkdir(parents=True,exist_ok=True)
            (directory/'runtime-failure.json').write_text(json.dumps(dict(
                scope='runtime/setup failure; no accepted precision or timing',pid=os.getpid(),
                error=repr(error),traceback=traceback.format_exc(),argv=sys.argv,
                validator_sha256=VALIDATOR_SHA256),indent=2)+'\n')
        raise
