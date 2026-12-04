"""Private ACL replay harness. Capture is untimed; every launch resets state.

No public wrapper/tiling is changed. Task Duration is collected with msprof.
Wall samples include stream synchronization and must be reported separately.
"""
import argparse
import ctypes as c
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--tokens', type=int, default=288)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--varlen', action='store_true')
    p.add_argument('--quartet', action='store_true')
    p.add_argument('--initial', action='store_true')
    p.add_argument('--weak-gate-stress',action='store_true',help='extra stress only: dt_bias offset -6; fixed eight cases never use it')
    p.add_argument('--repeat', type=int, default=5)
    p.add_argument('--result', type=Path, required=True)
    p.add_argument('--fp64-reference-dir', type=Path)
    p.add_argument('--c64', action='store_true')
    p.add_argument('--trace-directory',type=Path)
    p.add_argument('--timing-final-state',action='store_true',
                   help='include optional final-state export in timing, default off on both sides')
    p.add_argument('--core-bulk-directory',type=Path)
    p.add_argument('--full-bulk-directory',type=Path)
    p.add_argument('--slot-directory',type=Path)
    p.add_argument('--bridge-directory',type=Path)
    p.add_argument('--bridge-core',action='store_true')
    p.add_argument('--bridge-trace',action='store_true')
    p.add_argument('--bridge-production',type=Path)
    p.add_argument('--bridge-configs',nargs='+',default=['d','g','dg'])
    p.add_argument('--mixed-case-file',type=Path)
    p.add_argument('--confirm-bridge')
    p.add_argument('--confirm-reference',choices=['old','slot'],default='slot')
    p.add_argument('--confirm-slots',action='store_true',help='same-input slot FULL/original/slot FULL confirmation')
    p.add_argument('--simulator-target',choices=['slot_h','slot_full'],
                   help='single selected target launch, no output reads or precision work')
    p.add_argument('--sync-base',action='store_true',help='requires explicit-sync 14-argument private objects')
    a = p.parse_args()
    assert not (a.core_bulk_directory and a.full_bulk_directory)
    assert a.tokens % 32 == 0
    assert not (a.quartet and (a.initial or a.varlen))
    torch.npu.set_device(0)
    torch.manual_seed(20261201)
    t, h = a.tokens, a.heads
    cu = [0, t//8, 3*t//8, t] if a.varlen else [0, t]
    assert all(x % 32 == 0 for x in cu)
    ns = len(cu)-1
    shape = (1,t,h,128)
    def rand(shape, scale=1., bias=0., dtype=torch.float32):
        return (torch.randn(shape)*scale+bias).to(dtype).npu()
    q,k,v = [rand(shape,.05,dtype=torch.bfloat16) for _ in range(3)]
    g=rand(shape,1.25)
    beta=rand((1,t,h),.35,1.5)
    alog=rand((h,),.12)
    dt=rand((h*128,),1.65,-3.)
    if a.weak_gate_stress:dt=dt-6.
    initial=rand((ns,h,128,128),.005)
    out=torch.empty(shape,dtype=torch.bfloat16,device='npu')
    final=torch.empty((ns,h,128,128),dtype=torch.float32,device='npu')
    pairs=(8 if h==4 else 10) if a.varlen else h
    blocks=4*h if a.quartet else 2*pairs
    ring_count=h if a.quartet else pairs
    workspace_bytes=pairs*4*181*1024+128+(9*32+12*128)*blocks*2
    workspace=torch.empty(workspace_bytes,dtype=torch.uint8,device='npu')
    factor_bytes=t//32*h*29*1024
    trace_enabled=bool(a.trace_directory or a.bridge_trace)
    standard_trace_bytes=ns*h*blocks*3*5*1024 if trace_enabled else 0
    trace_bytes=standard_trace_bytes*(2 if a.slot_directory else 1)
    factors=torch.zeros((factor_bytes+trace_bytes,),dtype=torch.uint8,device='npu')
    def bits(f): return struct.unpack('I',struct.pack('f',f))[0]
    flags=3|4|16|64|(8 if a.varlen else 0)|(128|4096 if a.quartet else 0)
    words=[t//32,bits(128**-.5)>>16,bits(-5.),h,t,int(a.initial),1,1,
           ns*h,h,blocks,1,1,bits(1e-6),flags]
    words+=cu+[0]*(1025-len(cu))
    tiling=torch.tensor(words,dtype=torch.uint64).view(torch.uint8).npu()
    lib=c.CDLL(str(a.directory/'libreplay_acl.so'))
    lib.replay_load.argtypes=[c.c_char_p,c.c_char_p,c.POINTER(c.c_void_p),c.POINTER(c.c_void_p)]
    launch=lib.replay_launch_sync if a.sync_base else lib.replay_launch
    launch.argtypes=[c.c_void_p,c.c_uint32,c.c_void_p,c.POINTER(c.c_void_p)]
    tensors=[q,k,v,g,beta,alog,dt,initial,workspace,out,final,tiling,factors]
    pointers=[x.data_ptr() for x in tensors]
    if a.sync_base:
        acl=c.CDLL('libascendcl.so');sync=c.c_void_p()
        acl.aclrtGetHardwareSyncAddr.argtypes=[c.POINTER(c.c_void_p)]
        assert acl.aclrtGetHardwareSyncAddr(c.byref(sync))==0
        pointers.append(sync.value)
    argv=(c.c_void_p*len(pointers))(*pointers)
    stream=torch.npu.current_stream().npu_stream
    functions={}
    loaded_objects={}
    handles=[]
    modes=['full','capture','ho','h','prepare']+(['baseline'] if a.trace_directory else [])
    if a.core_bulk_directory or a.full_bulk_directory: modes+=['bulk_h']
    if a.full_bulk_directory: modes+=['bulk_full','bulk_ho']
    if a.slot_directory:
        modes+=['slot_h']
        if a.full_bulk_directory:modes+=['slot_full','slot_ho']
    if a.bridge_directory:
        assert a.slot_directory and a.full_bulk_directory and not a.trace_directory
        modes += [f'bridge_{config}_{mode}' for config in a.bridge_configs for mode in ('full','ho','h')]
        if a.bridge_production:modes += [f'bridge_{config}_production' for config in a.bridge_configs]
    for mode in modes:
        binary,fn=c.c_void_p(),c.c_void_p()
        binary_mode='full' if mode=='baseline' else mode
        if mode.startswith('bulk_'): binary_mode=mode[5:]+'_bulk'
        if mode.startswith('slot_'): binary_mode=mode[5:]+'_slots'
        if mode.startswith('bridge_'):
            _,config,target=mode.split('_');binary_mode=('full' if target=='production' else target)+'_bridge_'+config
        binary_path=(a.trace_directory if a.trace_directory and mode in ('full','ho','h')
            else a.directory)/(binary_mode+'.o')
        if mode.startswith('bulk_'):
            binary_path=(a.core_bulk_directory or a.full_bulk_directory)/(mode[5:]+'.o')
        if mode.startswith('slot_'): binary_path=a.slot_directory/(mode[5:]+'.o')
        if mode.startswith('bridge_'):
            binary_path=(a.bridge_production/config/'full.o' if target=='production' else a.bridge_directory/config/(target+'.o'))
        loaded_objects[mode]=dict(path=str(binary_path),sha256=hashlib.sha256(binary_path.read_bytes()).hexdigest(),entry='chunk_kda_c32_replay_'+binary_mode)
        e=lib.replay_load(str(binary_path).encode(),
            ('chunk_kda_c32_replay_'+binary_mode).encode(),c.byref(binary),c.byref(fn))
        if e: raise RuntimeError(('load',mode,e))
        functions[mode]=fn
        handles.append(binary)
    def run(mode):
        if os.getenv('KDA_REPLAY_PROGRESS'): print('START',mode,flush=True)
        torch.npu.synchronize()
        start=time.perf_counter_ns()
        e=launch(functions[mode],blocks,stream,argv)
        if e: raise RuntimeError(('launch',mode,e))
        torch.npu.synchronize()
        if os.getenv('KDA_REPLAY_PROGRESS'): print('DONE',mode,flush=True)
        return (time.perf_counter_ns()-start)/1000
    def state_snapshot():
        # final_state is populated by V128 baseline. Quartet has no final
        # export: read its final ring state after completion, outside timing.
        if not a.quartet: return final.cpu().clone()
        ring=workspace.cpu()
        chunks=t//32
        result=[]
        for head in range(h):
            begin=head*4*181*1024+(chunks-1)%4*180*1024+148*1024
            result.append(ring[begin:begin+32*1024].view(torch.bfloat16).clone())
        return torch.stack(result).reshape(h,2,128,64).permute(0,2,1,3).contiguous().reshape(1,h,128,128)
    if a.simulator_target:
        assert a.slot_directory and not a.trace_directory
        if a.simulator_target=='slot_h':run('prepare') # Actual V2 factors, no recurrent intermediates.
        run(a.simulator_target)
        print('DONE simulator target only; no host output reads',flush=True)
        return
    run('baseline' if a.trace_directory else 'full')
    reference=out.cpu().clone()
    state=state_snapshot()
    trace_files={}
    slot_trace_files={}
    def snapshot_trace(mode):
        if a.bridge_trace and not mode.startswith(('slot_','bridge_')):return
        if trace_enabled:
            trace_path=a.result.with_suffix('.'+mode+'.trace.bin')
            trace_path.write_bytes(bytes(factors[factor_bytes:factor_bytes+standard_trace_bytes].cpu().tolist()))
            trace_files[mode]=str(trace_path)
            if mode.startswith('slot_') and not a.bridge_trace:
                slot_path=a.result.with_suffix('.'+mode+'.slots.trace.bin')
                slot_path.write_bytes(bytes(factors[factor_bytes+standard_trace_bytes:].cpu().tolist()))
                slot_trace_files[mode]=str(slot_path)
    if a.trace_directory:
        run('full')
        assert torch.equal(out.cpu(),reference), 'trace changed FULL output'
        assert torch.equal(state_snapshot(),state), 'trace changed FULL state'
        snapshot_trace('full')
    capture_wall=run('capture')
    assert torch.equal(out.cpu(),reference), 'capture changed output'
    assert torch.equal(state_snapshot(),state), 'capture changed state'
    factor_reference=factors.clone()
    run('prepare')
    assert torch.equal(factors,factor_reference), 'standalone Prepare bytes mismatch'
    del factor_reference
    for mode in ['ho','h']:
        run(mode)
        assert torch.equal(state_snapshot(),state), (mode,'state mismatch')
        if mode=='ho': assert torch.equal(out.cpu(),reference), 'HO output mismatch'
        snapshot_trace(mode)
    if a.core_bulk_directory or a.full_bulk_directory:
        run('bulk_h')
        assert torch.equal(state_snapshot(),state), 'bulk H state mismatch'
        snapshot_trace('bulk_h')
    if a.full_bulk_directory:
        for mode in ('bulk_ho','bulk_full'):
            run(mode)
            assert torch.equal(state_snapshot(),state), (mode,'state mismatch')
            assert torch.equal(out.cpu(),reference), (mode,'output mismatch')
            snapshot_trace(mode)
    if a.slot_directory:
        for mode in (['slot_h','slot_ho','slot_full'] if a.full_bulk_directory else ['slot_h']):
            run(mode)
            assert torch.equal(state_snapshot(),state), (mode,'state mismatch')
            if mode!='slot_h':assert torch.equal(out.cpu(),reference),(mode,'output mismatch')
            snapshot_trace(mode)
    bridge_outputs={};bridge_states={};bridge_bytewise={}
    if a.bridge_directory:
        for config in a.bridge_configs:
            if a.bridge_production:
                run(f'bridge_{config}_production');production_output=out.cpu().clone();production_state=state_snapshot()
            run(f'bridge_{config}_full')
            candidate_output=out.cpu().clone();candidate_state=state_snapshot()
            if a.bridge_production:
                assert torch.equal(candidate_output,production_output) and torch.equal(candidate_state,production_state),(config,'trace vs production')
            bridge_outputs[config]=candidate_output;bridge_states[config]=candidate_state
            snapshot_trace(f'bridge_{config}_full')
            for target in ('ho','h'):
                run(f'bridge_{config}_{target}')
                assert torch.equal(state_snapshot(),candidate_state),(config,target,'state')
                if target=='ho':assert torch.equal(out.cpu(),candidate_output),(config,'HO output')
                snapshot_trace(f'bridge_{config}_{target}')
            if config=='g':
                assert torch.equal(candidate_output,reference) and torch.equal(candidate_state,state),'EarlyGamma changes rounding'
                bridge_bytewise[config]='same dtype original output/state bytewise'
            if config in ('gl','dgl'):
                partner='l' if config=='gl' else 'dl'
                assert torch.equal(candidate_output,bridge_outputs[partner]) and torch.equal(candidate_state,bridge_states[partner]),(config,'EarlyGamma rounding')
                bridge_bytewise[config]='output/state bytewise to '+partner
            if config=='dg' and 'd' in bridge_outputs:
                assert torch.equal(candidate_output,bridge_outputs['d']) and torch.equal(candidate_state,bridge_states['d']),'EarlyGamma changes BF16-D rounding'
                bridge_bytewise[config]='BF16-D output/state bytewise to d-only'
    # Precision above exports final state; measured calls follow the original
    # attention-only C64 scope. No recurrent state update is removed.
    words[6]=int(a.timing_final_state)
    timing_tiling=torch.tensor(words,dtype=torch.uint64).view(torch.uint8).npu()
    argv[11]=timing_tiling.data_ptr()
    samples={}
    measured_modes=(['h','bulk_h','h'] if a.core_bulk_directory else
        ['full','bulk_full','full','ho','bulk_ho','h','bulk_h'] if a.full_bulk_directory else
        ['full','ho','h','prepare','full']+(['baseline'] if a.trace_directory else []))
    if a.slot_directory:
        measured_modes=(['full','bulk_full','slot_full','full','ho','bulk_ho','slot_ho','h','bulk_h','slot_h']
            if a.full_bulk_directory else ['h','bulk_h','slot_h','h'])
    if a.bridge_directory:
        target='h' if a.bridge_core else 'full'
        measured_modes=['slot_'+target]+[f'bridge_{c}_{target}' for c in a.bridge_configs]+['slot_'+target]
        if target=='full':measured_modes += ['full']
    if a.confirm_bridge:
        measured_modes=[f'bridge_{a.confirm_bridge}_full','slot_full' if a.confirm_reference=='slot' else 'full',f'bridge_{a.confirm_bridge}_full']
    if a.confirm_slots:
        assert a.slot_directory and a.full_bulk_directory and not a.trace_directory
        measured_modes=['slot_full','full','slot_full']
    for mode in measured_modes:
        for _ in range(2): run(mode)
        key=mode if mode not in samples else mode+'_again'
        samples[key]=[run(mode) for _ in range(a.repeat)]
        if mode.startswith('bridge_') and mode.endswith('_full'):
            assert torch.equal(out.cpu(),bridge_outputs[mode.split('_')[1]]),(mode,'timed output mismatch')
        if mode in ('full','ho','baseline','bulk_full','bulk_ho','slot_full','slot_ho'):
            assert torch.equal(out.cpu(),reference), (mode,'timed-scope output mismatch')
    result=dict(tokens=t,heads=h,cu=cu,quartet=a.quartet,initial=a.initial,weak_gate_stress=a.weak_gate_stress,loaded_objects=loaded_objects,
                blocks=blocks,mix=2*blocks,workspace_bytes=workspace_bytes,
                immutable_alloc_bytes=factors.numel(),captured_payload_bytes=t//32*h*(28*1024+640),
                capture_full_wall_us=capture_wall,wall_us=samples,
                bytewise_output=True,bytewise_state=True,
                bytewise_timed_output=not bool(a.core_bulk_directory),
                bulk_h_state_bytewise=bool(a.core_bulk_directory or a.full_bulk_directory),
                bulk_full_output_state_bytewise=bool(a.full_bulk_directory),
                slot_h_state_bytewise=bool(a.slot_directory),
                slot_full_output_state_bytewise=bool(a.slot_directory and a.full_bulk_directory),
                precision_status='bytewise only; direct FP64 pending',
                correctness_output_final_state=True,
                explicit_hardware_sync_base=a.sync_base,
                timing_output_final_state=a.timing_final_state,
                prepare_only_wall_us=samples.get('prepare'))
    if trace_enabled:
        result['trace_files']=trace_files
        result['slot_trace_files']=slot_trace_files
        result['trace_layout_version']=2
        if a.slot_directory:result['slot_trace_observation_version']=2
        result['timing_status']='instrumented diagnostic wall only'
    if a.bridge_directory:
        result['bridge_bytewise']=bridge_bytewise
        result['bridge_configs']=a.bridge_configs
        result['bridge_trace_matches_production']=bool(a.bridge_production)
    if a.c64:
        from fla_npu.ops.ascendc import chunk_kda_fwd
        def baseline():
            return chunk_kda_fwd(q,k,v,g,beta,128**-.5,64,layout='BSND',
                initial_state=initial if a.initial else None,output_final_state=a.timing_final_state,
                cu_seqlens=cu if a.varlen else None,chunk_indices=None,safe_gate=True,
                lower_bound=-5.,use_gate_in_kernel=True,A_log=alog,dt_bias=dt,
                disable_recompute=False,return_intermediate_states=False,
                state_v_first=False,epsilon=1e-6,use_qk_l2norm_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,allow_neg_eigval=False,use_exp2=True)
        for _ in range(2):c64_correctness=baseline()
        torch.npu.synchronize()
        c64_output=c64_correctness[0].cpu().clone()
        values=[]
        for _ in range(a.repeat):
            at=time.perf_counter_ns(); baseline(); torch.npu.synchronize()
            values.append((time.perf_counter_ns()-at)/1000)
        result['c64_wall_us']=values
    if a.fp64_reference_dir:
        sys.path.insert(0,str(a.fp64_reference_dir))
        from executor_chunk_kda_fwd import _PreparedInputs, _reference_impl
        torch.set_num_threads(1)
        inputs=_PreparedInputs(q=q.cpu().double(),k=k.cpu().double(),
            v=v.cpu().double(),g=g.cpu().double(),beta=beta.cpu().double(),
            A_log=alog.cpu().double(),dt_bias=dt.cpu().double(),
            initial_state=initial.cpu().double() if a.initial else None,
            cu_seqlens=cu if a.varlen else None,chunk_indices=None,seed=20261201)
        spec=dict(layout='BSND',T=t,HV=h,K=128,chunk_size=32,scale=128**-.5,
            safe_gate=True,lower_bound=-5.,use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,
            epsilon=1e-6,output_final_state=True,disable_recompute=False,
            return_intermediate_states=False,state_v_first=False)
        expected=_reference_impl(inputs,spec)
        def metrics(actual,expected):
            actual=actual.double().reshape(expected.shape)
            valid=torch.isfinite(actual)&torch.isfinite(expected)
            diff=actual[valid]-expected[valid]
            return dict(nrmse=float(diff.square().mean().sqrt()/expected[valid].square().mean().sqrt()),
                maxabs=float(diff.abs().max()),nonfinite=int((~torch.isfinite(actual)).sum()))
        result['fp64_output']=metrics(reference,expected[0])
        result['fp64_state']=metrics(state,expected[1])
        result['precision_status']='bytewise passed; FP64 diagnostic, formal threshold undefined'
        if a.mixed_case_file:
            from kda_mixed_tolerance import comparator
            compare,receipt=comparator(a.mixed_case_file)
            result['mixed_rule']=receipt
            result['mixed_original_output']=compare(reference,expected[0],'attn_out')
            if a.c64:
                result['c64_output_precision']=dict(error=metrics(c64_output,expected[0]),mixed_output=compare(c64_output,expected[0],'attn_out'))
            result['mixed_original_state_auxiliary']=compare(state.float(),expected[1],'final_state_auxiliary')
            result['bridge_precision']={}
            for config in a.bridge_configs if a.bridge_directory else []:
                co,cs=bridge_outputs[config],bridge_states[config]
                result['bridge_precision'][config]=dict(output=metrics(co,expected[0]),state=metrics(cs,expected[1]),
                    mixed_output=compare(co,expected[0],'attn_out'),
                    mixed_state_auxiliary=compare(cs.float().reshape(expected[1].shape),expected[1],'final_state_auxiliary'))
            result['precision_status']='original mixed_tolerance_bm comparator; state extra diagnostic; no ATK runner'

    a.result.write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__': main()
