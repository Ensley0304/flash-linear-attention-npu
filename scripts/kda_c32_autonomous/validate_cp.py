#!/usr/bin/env python3
"""Private complete online double-summary CP check. Original input/FP64/mixed contract."""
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

GROUPS=20;MAX_JOBS=64;FACTOR_BYTES=29*1024;STATE_BYTES=32768
PREPARE_BYTES=GROUPS*4*181*1024+128+(9*32+12*128)*GROUPS*2
SCRATCH=PREPARE_BYTES;F_OFFSET=SCRATCH+GROUPS*180*1024
G_OFFSET=F_OFFSET+MAX_JOBS*STATE_BYTES;SEED_OFFSET=G_OFFSET+MAX_JOBS*STATE_BYTES
PRODUCT_OFFSET=SEED_OFFSET+MAX_JOBS*STATE_BYTES;FINAL=PRODUCT_OFFSET+8*65536
TRACE=FINAL+8*65536;WORKSPACE=TRACE+GROUPS*128


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build",type=Path,required=True)
    p.add_argument("--baseline-build",type=Path,required=True)
    p.add_argument("--reference-cp-build",type=Path,help="extra unchanged-math uint8 gate; not included in performance capture")
    p.add_argument("--bracket-reference",action="store_true",help="time the CP reference in A/B/A; retain G5 correctness report separately")
    p.add_argument("--case",default="h4-t16384-dense")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--skip-fp64",action="store_true")
    p.add_argument("--weak",action="store_true",help="extra stress only, never substitute a model row")
    p.add_argument("--repeat",type=int,default=5)
    p.add_argument("--segments",type=int)
    p.add_argument("--card",type=int,default=6)
    p.add_argument("--chip",type=int,default=0)
    p.add_argument("--c64",action="store_true")
    p.add_argument("--diagnostic-tokens",type=int,help="extra dense boundary, never a model row")
    p.add_argument("--dump-context",type=Path,help="untimed real-factor/math diagnosis only")
    p.add_argument("--wait-idle-seconds",type=int,default=0)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.bracket_reference and not a.reference_cp_build:p.error("bracket-reference requires reference-cp-build")
    selector=os.getenv("ASCEND_RT_VISIBLE_DEVICES","")
    assert re.fullmatch(r"\d+",selector) and 0<=int(selector)<16,"select one physical A3 chip"
    assert int(selector)==2*a.card+a.chip,"physical selector and occupancy guard must name the same chip"
    check=subprocess.run(["npu-smi","info","-t","proc-mem","-i",str(a.card),"-c",str(a.chip)],capture_output=True,text=True,check=True)
    assert a.wait_idle_seconds or not re.search(r"Process id:\s*\d+",check.stdout),"target chip occupied; context not opened"
    import torch
    import torch_npu
    # Imports can take seconds while another user starts a job.
    idle_start=time.monotonic();last_foreign=None
    while True:
        check=subprocess.run(["npu-smi","info","-t","proc-mem","-i",str(a.card),"-c",str(a.chip)],capture_output=True,text=True,check=True)
        now=time.monotonic();occupied=bool(re.search(r"Process id:\s*\d+",check.stdout))
        if occupied:last_foreign=now
        if not occupied and (last_foreign is None or now-last_foreign>2):break
        if not a.wait_idle_seconds or now-idle_start>a.wait_idle_seconds:
            raise RuntimeError("target chip occupied after imports; no NPU context opened")
        time.sleep(.5)
    torch.set_num_threads(1);torch.npu.set_device(0)
    assert torch.npu.get_device_name(0)=="Ascend910_9362"
    case=next(c for c in read_cases()["cases"] if c["id"]==a.case)
    assert not case["varlen"] and case["heads"]==4,"this CP prototype supports dense H4 only"
    if a.diagnostic_tokens:
        assert a.diagnostic_tokens>0 and a.diagnostic_tokens%32==0
        case=dict(case,tokens=a.diagnostic_tokens)
    h,t=case["heads"],case["tokens"];n=t//32;segments=a.segments or 6
    assert h*(segments-1)<=GROUPS and 2<=segments<=n and h*segments<=MAX_JOBS
    jobs=[]
    for head in range(h):
        for seg in range(segments):
            jobs.append([head,n*seg//segments,n*(seg+1)//segments,int(seg==0),
                         len(jobs)-1 if seg else 0,seg,len(jobs),0])
    config=[h,n,len(jobs),segments,0,1]+[x for j in jobs for x in j]+[0]*((MAX_JOBS-len(jobs))*8)
    torch.manual_seed(20261201);shape=(1,t,h,128)
    def rand(shape,scale=1.,bias=0.,dtype=torch.float32):
        return (torch.randn(shape)*scale+bias).to(dtype).npu()
    q,k,v=[rand(shape,.05,dtype=torch.bfloat16) for _ in range(3)]
    g=rand(shape,1.25);beta=rand((1,t,h),.35,1.5)
    alog,dt=rand((h,),.12),rand((h*128,),1.65,-3.)
    words,cu,blocks,baseline_bytes=tiling_words(case)
    initial=rand((1,h,128,128),.005)
    if a.weak:g-=8.
    x=[q,k,v,g,beta,alog,dt,initial]
    workspace=torch.empty(WORKSPACE,dtype=torch.uint8,device="npu")
    factors=torch.empty(n*h*FACTOR_BYTES,dtype=torch.uint8,device="npu")
    out=torch.empty(shape,dtype=torch.bfloat16,device="npu")
    final=torch.empty((1,h,128,128),device="npu")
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
    candidate,identity=load(a.build,"cp-build.json")
    baseline,base_identity=load(a.baseline_build,"selected-build.json")
    args=(ct.c_void_p*14)(*[z.data_ptr() for z in [*x,workspace,out,final,cfg,factors]],sync.value)
    base_args=(ct.c_void_p*14)(*[z.data_ptr() for z in [*x,base_ws,base_out,base_final,tiling,factors]],sync.value)
    def launch(fn,args,count):
        torch.npu.synchronize();start=time.monotonic()
        err=lib.replay_launch_sync(fn,count,torch.npu.current_stream().npu_stream,args)
        assert err==0,err
        torch.npu.synchronize()
        return (time.monotonic()-start)*1e6
    def equal(x,y):return torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    def snapshot():
        return workspace[FINAL:FINAL+h*STATE_BYTES].cpu().view(torch.bfloat16).reshape(1,h,128,128).float()
    snapshots=[]
    for poison in (0xa5,0x5a):
        workspace.fill_(poison);factors.fill_(poison);out.fill_(float("nan"))
        launch(candidate,args,GROUPS)
        snapshots.append((out.cpu().clone(),snapshot()))
    assert all(equal(x,y) for x,y in zip(*snapshots)),"poison instability"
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
        torch.save(dict(case=case,weak=a.weak,model_case=not a.weak,inputs=[z.cpu() for z in x],factors=factors.cpu(),
            baseline_output=base_out.cpu(),baseline_state=base_state,candidate_output=actual,candidate_state=state,
            cp_summary_f=workspace[F_OFFSET:G_OFFSET].cpu(),cp_summary_g=workspace[G_OFFSET:SEED_OFFSET].cpu(),
            cp_seeds=workspace[SEED_OFFSET:PRODUCT_OFFSET].cpu()),a.dump_context)
    result=dict(case=a.case,heads=h,tokens=t,diagnostic_tokens=a.diagnostic_tokens,weak=a.weak,loaded=identity,baseline=base_identity,
        output_uint8_equal=output_equal,state_uint8_equal=state_equal,finite=True,poison_equal=True,
        workspace_bytes=WORKSPACE,factor_bytes=factors.numel(),jobs=jobs)
    receipt=json.loads((a.build/"cp-build.json").read_text())
    result["trace_enabled"]=receipt.get("trace_enabled",False)
    if result["trace_enabled"]:
        endpoints=workspace[TRACE:WORKSPACE].cpu().view(torch.uint32).reshape(GROUPS,32)[:,:5].tolist()
        result["phase_endpoint_cycles"]=endpoints
        result["same_core_phase_elapsed_cycles"]=[[(r[i+1]-r[i])%2**32 for i in range(4)] for r in endpoints]
        result["phase_names"]=["online_prepare","summaries","seed_merges","replay"]
        result["trace_note"]="diagnostic trace only; same-core cycle deltas, not accepted Task Duration"
    result.update(segments=segments,math_changed=True,model_case=not (a.weak or a.diagnostic_tokens))
    if a.reference_cp_build:
        reference,reference_identity=load(a.reference_cp_build,"cp-build.json")
        reference_ws=torch.empty_like(workspace);reference_out=torch.empty_like(out)
        reference_args=(ct.c_void_p*14)(*[z.data_ptr() for z in [*x,reference_ws,reference_out,final,cfg,factors]],sync.value)
        reference_ws.fill_(0x3c);reference_out.fill_(float("nan"));launch(reference,reference_args,GROUPS)
        reference_state=reference_ws[FINAL:FINAL+h*STATE_BYTES].cpu().view(torch.bfloat16).reshape(1,h,128,128).float()
        assert equal(actual,reference_out.cpu()) and equal(state,reference_state),"changed scheduling differs from the private CP reference"
        result.update(reference_cp_loaded=reference_identity,reference_cp_output_state_uint8_equal=True)
    if segments>2:
        matrix=workspace[F_OFFSET:G_OFFSET].cpu().view(torch.bfloat16).reshape(MAX_JOBS,128,128).double()
        seeds=workspace[SEED_OFFSET:PRODUCT_OFFSET].cpu().view(torch.bfloat16).reshape(MAX_JOBS,128,128).double()
        gg=workspace[G_OFFSET:SEED_OFFSET].cpu().view(torch.bfloat16).reshape(MAX_JOBS,128,128).double()
        product=workspace[PRODUCT_OFFSET:PRODUCT_OFFSET+h*65536].cpu().view(torch.float32).reshape(h,128,128)
        checks=[]
        for head in range(h):
            slot=head*segments+segments-2;expected_product=matrix[slot]@seeds[slot]
            bound=(128*2**-24/(1-128*2**-24))*(matrix[slot].abs()@seeds[slot].abs())
            assert ((product[head].double()-expected_product).abs()<=bound+1e-35).all(),"merge product outside FP32 dot bound"
            expected_seed=(product[head]+gg[slot].float()).bfloat16()
            assert equal(expected_seed,seeds[slot+1].bfloat16()),"merge seed cast mismatch"
            checks.append(dict(head=head,max_abs=float((product[head].double()-expected_product).abs().max())))
        result["last_merge_checks"]=checks
        result["summary_f_stats"]=[dict(head=head,segment=seg,
            nonzero=int((matrix[head*segments+seg]!=0).sum()),
            max_abs=float(matrix[head*segments+seg].abs().max())) for head in range(h) for seg in range(1,segments-1)]
    config[5]=0
    timing_config=torch.tensor(config,dtype=torch.uint64).view(torch.uint8).npu()
    args[11]=timing_config.data_ptr()
    measurement_begin=time.monotonic()
    timing_words,_,_,_=tiling_words(case,export_state=False)
    timing_tiling=torch.tensor(timing_words,dtype=torch.uint64).view(torch.uint8).npu()
    base_args[11]=timing_tiling.data_ptr()
    if a.bracket_reference:
        baseline=reference;base_args=reference_args;base_args[11]=timing_config.data_ptr();blocks=GROUPS
        result["timing_baseline_identity"]=reference_identity
    else:result["timing_baseline_identity"]=base_identity
    for _ in range(2):launch(baseline,base_args,blocks)
    result["baseline_wall_us"]=[launch(baseline,base_args,blocks) for _ in range(a.repeat)]
    for _ in range(2):launch(candidate,args,GROUPS)
    result["wall_us"]=[launch(candidate,args,GROUPS) for _ in range(a.repeat)]
    assert equal(actual,out.cpu()),"timing output differs"
    for _ in range(2):launch(baseline,base_args,blocks)
    result["bracket_wall_us"]=[launch(baseline,base_args,blocks) for _ in range(a.repeat)]
    if a.c64:
        from fla_npu.ops.ascendc import chunk_kda_fwd
        def c64():
            return chunk_kda_fwd(q,k,v,g,beta,128**-.5,64,layout="BSND",initial_state=None,
                output_final_state=False,cu_seqlens=None,chunk_indices=None,safe_gate=True,lower_bound=-5.,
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
            cu_seqlens=None,chunk_indices=None,seed=20261201)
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
    (a.output/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("case","output_uint8_equal","state_uint8_equal","precision_pass","segments","wall_us")}))
    if result["precision_pass"] is False:raise SystemExit(1)


if __name__=="__main__":main()
