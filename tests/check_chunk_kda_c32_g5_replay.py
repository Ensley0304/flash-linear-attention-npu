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
if os.getenv('KDA_HARNESS_STACK'):
    import faulthandler
    faulthandler.dump_traceback_later(60,repeat=True)


def raw_equal(a,b):
    return torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--g3-baseline-directory',type=Path)
    p.add_argument('--g4-baseline-directory',type=Path)
    p.add_argument('--slot-control-directory',type=Path)
    p.add_argument('--source-control-directory',type=Path)
    p.add_argument('--g5-production-directory',type=Path)
    p.add_argument('--g5-key',required=True)
    p.add_argument('--trace-off-directory',type=Path)
    p.add_argument('--score-dump-directory',type=Path)
    p.add_argument('--score-reference-directory',type=Path)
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
    p.add_argument('--supply-trace',action='store_true',help='second independent tail: producer phase completion observations')
    p.add_argument('--pool-directory',type=Path,help='private H8 dense P8/P12 pool controls, both20 resident MIX')
    p.add_argument('--pool-reverse',action='store_true')
    p.add_argument('--pool-poison-check',action='store_true',help='correctness only: poison output/state/ring before each pool launch')
    p.add_argument('--pool-schedule-directory',type=Path)
    p.add_argument('--pool-diagnostic',action='store_true')
    p.add_argument('--pool-lag',action='store_true')
    p.add_argument('--pool-causal-trace',action='store_true')
    p.add_argument('--allow-a2-pool',action='store_true',help='private910B3 test only; requires queried>=20 Cube/40Vector')
    p.add_argument('--fixed8-directory',type=Path,help='fixed original8P8C mapping,16MIX; optional V128 output lag')
    p.add_argument('--fixed8-compare',action='store_true')
    p.add_argument('--prepare-batch-compare',action='store_true',help='fixed mapping old/new/old; no lag variable')
    p.add_argument('--prepare-service-trace',action='store_true',help='fixed P8 sparse8/9/128/129 true phase completions')
    p.add_argument('--prepare-candidate-directory',type=Path,help='generic fixed-mapping A+B full/capture entries')
    p.add_argument('--prepare-route',choices=['old','g','gl','dgl','l'])
    p.add_argument('--prepare-model-compare',action='store_true')
    p.add_argument('--prepare-best-reference',action='store_true',help='also time frozen P12 as separate best-selection reference')
    p.add_argument('--g4-candidate','--independent-y-inputs',dest='g4_candidate',action='store_true',help='private loader only, no extra epochs; G3 follows compiled on/off object tag')
    p.add_argument('--operand-ready-directory',type=Path,help='G4 complete FULL/capture/HO/H/Prepare')
    p.add_argument('--operand-ready-config')
    p.add_argument('--no-factor-prefetch',action='store_true',help='short protocol regression only')
    p.add_argument('--g5-trace',action='store_true',help='new18-sample input-lease trace; no legacy macros')
    p.add_argument('--g4-trace',action='store_true',help='separate9-sample operand schema, no legacy trace macros')
    p.add_argument('--fixed8-trace',action='store_true',help='diagnostic objects only; consecutive chunks8..11, independent GM')
    p.add_argument('--pool-lag-compare',action='store_true')
    p.add_argument('--lag-reverse',action='store_true')
    p.add_argument('--selected-full',help='time one already-validated private FULL entry; correctness checks remain')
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
    assert not a.pool_directory or (a.heads==8 and not a.varlen and not a.quartet and a.sync_base and a.bridge_directory and 'dgl' in a.bridge_configs)
    assert not a.supply_trace or (a.bridge_trace and a.slot_directory)
    assert not (a.core_bulk_directory and a.full_bulk_directory)
    assert a.tokens % 32 == 0
    assert not (a.quartet and (a.initial or a.varlen))
    torch.npu.set_device(0)
    if a.pool_directory or a.fixed8_directory:
        name=torch.npu.get_device_name(0)
        assert name=='Ascend910_9362' or (a.allow_a2_pool and name=='Ascend910B3'),'private fixed-model test SoC guard'
    if os.getenv('KDA_REPLAY_PROGRESS'):print('INIT device ready',flush=True)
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
    trace_enabled=bool(a.trace_directory or a.bridge_trace or a.pool_causal_trace or a.fixed8_trace)
    standard_trace_bytes=ns*h*blocks*3*5*1024 if trace_enabled else 0
    trace_bytes=standard_trace_bytes*(2 if a.slot_directory else 1)
    if a.pool_causal_trace:
        assert a.pool_schedule_directory and not a.bridge_trace and not a.trace_directory
        trace_bytes=20*3*8*1024
    if a.g4_trace:
        assert a.operand_ready_directory and not trace_enabled
        trace_bytes=ns*h*blocks*3*9*1024
    if a.g5_trace:
        assert not a.g4_trace and not trace_enabled
        trace_bytes=ns*h*blocks*3*18*1024
    if a.score_dump_directory:
        assert a.score_reference_directory and not a.g4_trace and not trace_enabled
        trace_bytes=(factor_bytes//(29*1024))*32*1024
    factors=torch.zeros((factor_bytes+trace_bytes,),dtype=torch.uint8,device='npu')
    def bits(f): return struct.unpack('I',struct.pack('f',f))[0]
    flags=3|4|16|64|(8 if a.varlen else 0)|(128|4096 if a.quartet else 0)
    if a.no_factor_prefetch:flags&=~64
    words=[t//32,bits(128**-.5)>>16,bits(-5.),h,t,int(a.initial),1,1,
           ns*h,h,blocks,1,1,bits(1e-6),flags]
    words+=cu+[0]*(1025-len(cu))
    tiling=torch.tensor(words,dtype=torch.uint64).view(torch.uint8).npu()
    lib=c.CDLL(str(a.directory/'libreplay_acl.so'))
    queried_cores={}
    if a.allow_a2_pool:
        for attr,minimum in (('cube',20),('vector',40)):
            fn=getattr(lib,'replay_'+attr+'_count');fn.argtypes=[c.c_uint32,c.POINTER(c.c_int64)]
            count=c.c_int64();assert fn(0,c.byref(count))==0 and count.value>=minimum,(attr,count.value)
            queried_cores[attr]=count.value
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
    if os.getenv('KDA_REPLAY_PROGRESS'):print('INIT inputs ready',flush=True)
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
    if a.pool_directory:modes+=['pool8','pool12']
    if a.pool_schedule_directory:
        assert a.pool_directory
        modes+=['pool12_full','pool12_ho','pool12_h']+(['pool12_lag'] if a.pool_lag else [])
    if a.fixed8_directory:
        assert a.heads==8 and not a.varlen and a.bridge_directory and 'dgl' in a.bridge_configs
        modes+=['fixed8_full','fixed8_lag','fixed8_ho','fixed8_h','fixed8_lag_ho','fixed8_lag_h']
    if a.prepare_candidate_directory:
        assert a.prepare_route and a.bridge_directory
        modes+=['batch_full','batch_capture']
    if a.operand_ready_directory:
        assert a.g4_candidate and a.operand_ready_config and a.prepare_route
        modes += ['g4_full','g4_capture','g4_ho','g4_h','g4_prepare']
        if a.g3_baseline_directory:modes+=['accepted_full','accepted_ho','accepted_h']
        if a.g4_baseline_directory:modes+=['current_full','current_ho','current_h']
        if a.slot_control_directory:modes+=['c1_full','c1_ho','c1_h']
        if a.source_control_directory:modes+=['source_full','source_ho','source_h']
        if a.trace_off_directory:modes+=['notrace_full']
        if a.score_dump_directory:modes+=['score_ref_capture']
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
        entry='chunk_kda_c32_replay_'+binary_mode
        if mode.startswith('pool'):
            binary_path=(a.pool_directory if mode in ('pool8','pool12') else a.pool_schedule_directory)/(mode+'.o');entry='chunk_kda_c32_'+mode
        if mode.startswith('fixed8_'):
            binary_path=a.fixed8_directory/(mode+'.o');entry='chunk_kda_c32_'+mode
        if mode.startswith('batch_'):
            target=mode[6:];binary_path=a.prepare_candidate_directory/a.prepare_route/(target+'.o')
            entry=f'chunk_kda_c32_prepare_ab_{a.prepare_route}_{target}'
        if mode.startswith('accepted_'):
            target=mode[9:];plain=a.operand_ready_config.rsplit('_',1)[0]
            binary_path=a.g3_baseline_directory/plain/(target+'.o')
            entry=f'chunk_kda_c32_g3_{plain}_{target}'
        if mode.startswith('current_'):
            target=mode[8:];binary_path=a.g4_baseline_directory/a.operand_ready_config/(target+'.o')
            entry=f'chunk_kda_c32_g4_{a.operand_ready_config}_{target}'
        if mode.startswith('c1_'):
            control_key=a.g5_key.rsplit('_p',1)[0]+'_p0'
            target=mode[3:];binary_path=a.slot_control_directory/control_key/(target+'.o')
            entry=f'chunk_kda_c32_g5_{control_key}_{target}'
        if mode.startswith('source_'):
            control_key=a.g5_key.rsplit('_s',1)[0]+'_s0_p0';target=mode[7:]
            binary_path=a.source_control_directory/control_key/(target+'.o')
            entry=f'chunk_kda_c32_g5_{control_key}_{target}'
        if mode=='notrace_full':
            binary_path=a.trace_off_directory/a.g5_key/'full.o'
            entry=f'chunk_kda_c32_g5_{a.g5_key}_full'
        if mode=='score_ref_capture':
            binary_path=a.score_reference_directory/a.operand_ready_config/'capture.o'
            entry=f'chunk_kda_c32_g4_{a.operand_ready_config}_capture'
        if mode.startswith('g4_'):
            target=mode[3:];binary_path=a.operand_ready_directory/a.g5_key/(target+'.o')
            entry=f'chunk_kda_c32_g5_{a.g5_key}_{target}'
            if a.g5_trace and target!='full':binary_path=a.g5_production_directory/a.g5_key/(target+'.o')
            if a.score_dump_directory and target in ('capture','prepare'):binary_path=a.score_dump_directory/a.g5_key/(target+'.o')
        loaded_objects[mode]=dict(path=str(binary_path),sha256=hashlib.sha256(binary_path.read_bytes()).hexdigest(),entry=entry)
        e=lib.replay_load(str(binary_path).encode(),
            entry.encode(),c.byref(binary),c.byref(fn))
        if e: raise RuntimeError(('load',mode,e))
        functions[mode]=fn
        handles.append(binary)
    def run(mode):
        if os.getenv('KDA_REPLAY_PROGRESS'): print('START',mode,flush=True)
        if a.supply_trace or a.pool_causal_trace or a.g4_trace or a.g5_trace:
            factors[factor_bytes:].zero_() # No stale producer rows in replay modes.
        torch.npu.synchronize()
        start=time.perf_counter_ns()
        if a.pool_directory:argv[11]=pool_tiling.data_ptr() if mode.startswith('pool') else current_tiling.data_ptr()
        e=launch(functions[mode],20 if mode.startswith('pool') else blocks,stream,argv)
        if e: raise RuntimeError(('launch',mode,e))
        torch.npu.synchronize()
        if os.getenv('KDA_REPLAY_PROGRESS'): print('DONE',mode,flush=True)
        return (time.perf_counter_ns()-start)/1000
    current_tiling=tiling
    if a.pool_directory:
        pool_words=words.copy();pool_words[10]=20
        pool_tiling=torch.tensor(pool_words,dtype=torch.uint64).view(torch.uint8).npu()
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
    supply_trace_files={}
    pool_causal_trace_files={}
    def snapshot_trace(mode):
        if a.fixed8_trace and not mode.startswith('fixed8_'):return
        if a.pool_causal_trace:
            if mode in ('pool12_full','pool12_ho','pool12_h','pool12_lag'):
                path=a.result.with_suffix('.'+mode+'.causal.bin')
                path.write_bytes(bytes(factors[factor_bytes:].cpu().tolist()))
                pool_causal_trace_files[mode]=str(path)
            return
        if a.bridge_trace and not mode.startswith(('slot_','bridge_')):return
        if trace_enabled:
            trace_path=a.result.with_suffix('.'+mode+'.trace.bin')
            trace_path.write_bytes(bytes(factors[factor_bytes:factor_bytes+standard_trace_bytes].cpu().tolist()))
            trace_files[mode]=str(trace_path)
            if a.supply_trace:
                supply_path=a.result.with_suffix('.'+mode+'.supply.trace.bin')
                supply_path.write_bytes(bytes(factors[factor_bytes+standard_trace_bytes:factor_bytes+2*standard_trace_bytes].cpu().tolist()))
                supply_trace_files[mode]=str(supply_path)
            if (mode.startswith('slot_') and not a.bridge_trace) or (a.fixed8_trace and mode.startswith('fixed8_')):
                slot_path=a.result.with_suffix('.'+mode+'.slots.trace.bin')
                slot_path.write_bytes(bytes(factors[factor_bytes+standard_trace_bytes:].cpu().tolist()))
                slot_trace_files[mode]=str(slot_path)
    if a.trace_directory:
        run('full')
        assert raw_equal(out.cpu(),reference), 'trace changed FULL output'
        assert raw_equal(state_snapshot(),state), 'trace changed FULL state'
        snapshot_trace('full')
    capture_wall=run('capture')
    assert raw_equal(out.cpu(),reference), 'capture changed output'
    assert raw_equal(state_snapshot(),state), 'capture changed state'
    factor_reference=factors.clone()
    run('prepare')
    assert raw_equal(factors,factor_reference), 'standalone Prepare bytes mismatch'
    del factor_reference
    for mode in ['ho','h']:
        run(mode)
        assert raw_equal(state_snapshot(),state), (mode,'state mismatch')
        if mode=='ho': assert raw_equal(out.cpu(),reference), 'HO output mismatch'
        snapshot_trace(mode)
    if a.core_bulk_directory or a.full_bulk_directory:
        run('bulk_h')
        assert raw_equal(state_snapshot(),state), 'bulk H state mismatch'
        snapshot_trace('bulk_h')
    if a.full_bulk_directory:
        for mode in ('bulk_ho','bulk_full'):
            run(mode)
            assert raw_equal(state_snapshot(),state), (mode,'state mismatch')
            assert raw_equal(out.cpu(),reference), (mode,'output mismatch')
            snapshot_trace(mode)
    if a.slot_directory:
        for mode in (['slot_h','slot_ho','slot_full'] if a.full_bulk_directory else ['slot_h']):
            run(mode)
            assert raw_equal(state_snapshot(),state), (mode,'state mismatch')
            if mode!='slot_h':assert raw_equal(out.cpu(),reference),(mode,'output mismatch')
            snapshot_trace(mode)
    bridge_outputs={};bridge_states={};bridge_bytewise={}
    if a.bridge_directory:
        for config in a.bridge_configs:
            if a.bridge_production:
                run(f'bridge_{config}_production');production_output=out.cpu().clone();production_state=state_snapshot()
            run(f'bridge_{config}_full')
            candidate_output=out.cpu().clone();candidate_state=state_snapshot()
            if a.bridge_production:
                assert raw_equal(candidate_output,production_output) and raw_equal(candidate_state,production_state),(config,'trace vs production')
            if a.prepare_service_trace:
                assert h==8 and not a.varlen
                ring=workspace.cpu();trusted=factors[:factor_bytes].cpu()
                for chunk in range(max(0,t//32-4),t//32):
                    for head in range(h):
                        base=head*4*181*1024;rec=base+(chunk%4)*180*1024
                        meta=base+4*180*1024+(chunk%4)*1024;ref=(chunk*h+head)*29*1024
                        assert raw_equal(ring[rec+24*1024:rec+52*1024],trusted[ref:ref+28*1024]),'trace prepared factor suffix'
                        assert raw_equal(ring[meta:meta+640],trusted[ref+28*1024:ref+28*1024+640]),'trace metadata suffix'
                del ring,trusted
            bridge_outputs[config]=candidate_output;bridge_states[config]=candidate_state
            snapshot_trace(f'bridge_{config}_full')
            for target in ('ho','h'):
                run(f'bridge_{config}_{target}')
                assert raw_equal(state_snapshot(),candidate_state),(config,target,'state')
                if target=='ho':assert raw_equal(out.cpu(),candidate_output),(config,'HO output')
                snapshot_trace(f'bridge_{config}_{target}')
            if config=='g':
                assert raw_equal(candidate_output,reference) and raw_equal(candidate_state,state),'EarlyGamma changes rounding'
                bridge_bytewise[config]='same dtype original output/state bytewise'
            if config in ('gl','dgl'):
                partner='l' if config=='gl' else 'dl'
                assert raw_equal(candidate_output,bridge_outputs[partner]) and raw_equal(candidate_state,bridge_states[partner]),(config,'EarlyGamma rounding')
                bridge_bytewise[config]='output/state bytewise to '+partner
            if config=='dg' and 'd' in bridge_outputs:
                assert raw_equal(candidate_output,bridge_outputs['d']) and raw_equal(candidate_state,bridge_states['d']),'EarlyGamma changes BF16-D rounding'
                bridge_bytewise[config]='BF16-D output/state bytewise to d-only'
    if a.prepare_candidate_directory:
        expected_output=reference if a.prepare_route=='old' else bridge_outputs[a.prepare_route]
        expected_state=state if a.prepare_route=='old' else bridge_states[a.prepare_route]
        out.fill_(float('nan'));final.fill_(float('nan'));workspace.fill_(0xa5)
        run('batch_full')
        assert raw_equal(out.cpu(),expected_output) and raw_equal(state_snapshot(),expected_state),'batched FULL output/state'
        trusted=factors[:factor_bytes].cpu().reshape(-1,29*1024)
        factors[:factor_bytes].fill_(0xa5)
        out.fill_(float('nan'));final.fill_(float('nan'));workspace.fill_(0xa5)
        run('batch_capture')
        assert raw_equal(out.cpu(),expected_output) and raw_equal(state_snapshot(),expected_state),'batched capture output/state'
        captured=factors[:factor_bytes].cpu().reshape(-1,29*1024)
        assert raw_equal(trusted[:,:28*1024+640],captured[:,:28*1024+640]),'full-T projection/M-A/metadata bytes'
        del trusted,captured
    if a.operand_ready_directory:
        expected_output=reference if a.prepare_route=='old' else bridge_outputs[a.prepare_route]
        expected_state=state if a.prepare_route=='old' else bridge_states[a.prepare_route]
        trusted=factors[:factor_bytes].cpu().reshape(-1,29*1024)
        if a.score_dump_directory:
            workspace.fill_(0xa5);factors[factor_bytes:].fill_(0xa5)
            run('score_ref_capture')
            assert raw_equal(out.cpu(),expected_output) and raw_equal(state_snapshot(),expected_state)
            assert raw_equal(factors[:factor_bytes].cpu().reshape(-1,29*1024)[:,:28*1024+640],trusted[:,:28*1024+640])
            score_reference=factors[factor_bytes:].cpu().clone()
            assert bool((score_reference.reshape(-1,4096)!=0xa5).any(1).all()),'unwritten full-T score block'
            score_hashes={'baseline':hashlib.sha256(memoryview(score_reference.numpy())).hexdigest()}
        check_modes=['g4_full','g4_capture','g4_ho','g4_h','g4_prepare']
        if a.g3_baseline_directory:check_modes+=['accepted_full','accepted_ho','accepted_h']
        if a.g4_baseline_directory:check_modes+=['current_full','current_ho','current_h']
        if a.slot_control_directory:check_modes+=['c1_full','c1_ho','c1_h']
        if a.source_control_directory:check_modes+=['source_full','source_ho','source_h']
        if a.trace_off_directory:check_modes+=['notrace_full']
        for mode in check_modes:
            out.fill_(float('nan'));final.fill_(float('nan'));workspace.fill_(0xa5)
            if mode in ('g4_capture','g4_prepare'):
                factors[:factor_bytes].fill_(0xa5)
                if a.score_dump_directory:factors[factor_bytes:].fill_(0xa5)
            run(mode)
            if a.g4_trace or a.g5_trace:
                a.result.with_suffix('.'+mode+'.operand.bin').write_bytes(bytes(factors[factor_bytes:].cpu().tolist()))
                if mode=='g4_full':
                    # Check every resident ring's last task, not head==pair
                    # for the balanced varlen queues or quartet consumer split.
                    ring=workspace.cpu()
                    for ri in range(ring_count):
                        if a.varlen and h==4:seq,head=(2,ri) if ri<4 else (1,ri-4)
                        elif a.varlen and h==8:seq,head=((1,ri) if ri<4 else (0,ri) if ri<8 else (0,1 if ri==8 else 3))
                        else:seq,head=0,ri
                        first=cu[seq]//32;length=(cu[seq+1]-cu[seq])//32
                        for ch in range(max(0,length-4),length):
                            record=ri*4*181*1024+(ch%4)*180*1024
                            meta=ri*4*181*1024+4*180*1024+(ch%4)*1024
                            ref=(first+ch)*h+head
                            assert raw_equal(ring[record+24*1024:record+52*1024],trusted[ref,:28*1024]),'G4 trace ring fields'
                            assert raw_equal(ring[meta:meta+640],trusted[ref,28*1024:28*1024+640]),'G4 trace ring metadata'
                    del ring
            if mode!='g4_prepare':
                assert raw_equal(state_snapshot(),expected_state),(mode,'state')
                if mode not in ('g4_h','accepted_h','current_h','c1_h','source_h'):assert raw_equal(out.cpu(),expected_output),(mode,'output')
            if mode in ('g4_capture','g4_prepare'):
                captured=factors[:factor_bytes].cpu().reshape(-1,29*1024)
                assert raw_equal(captured[:,:28*1024+640],trusted[:,:28*1024+640]),(mode,'unique full-T prepared fields')
                del captured
                if a.score_dump_directory:
                    observed=factors[factor_bytes:].cpu()
                    assert raw_equal(observed,score_reference),(mode,'full-T score factors and FP32 S1')
                    score_hashes[mode]=hashlib.sha256(memoryview(observed.numpy())).hexdigest()
                    del observed
        del trusted
    # Precision above exports final state; measured calls follow the original
    # attention-only C64 scope. No recurrent state update is removed.
    if a.pool_directory or a.fixed8_directory:
        suffix_begin=max(0,t//32-4)
        trusted_suffix=factors[suffix_begin*h*29*1024:factor_bytes].cpu()
        producer_suffix=None
        def prepared_suffix(mode):
            ring=workspace.cpu();observed=[]
            for chunk in range(suffix_begin,t//32):
                for head in range(h):
                    base=head*4*181*1024
                    rec=base+(chunk%4)*180*1024
                    meta=base+4*180*1024+(chunk%4)*1024
                    ref=((chunk-suffix_begin)*h+head)*29*1024
                    assert raw_equal(ring[rec+24*1024:rec+52*1024],trusted_suffix[ref:ref+28*1024]),(mode,head,chunk,'Q/Kres/M/A')
                    assert raw_equal(ring[meta:meta+640],trusted_suffix[ref+28*1024:ref+28*1024+640]),(mode,head,chunk,'beta/gamma')
                    observed += [ring[rec:rec+52*1024],ring[rec+60*1024:rec+68*1024],ring[meta:meta+640]]
            current=torch.cat(observed)
            return current
        for mode in (('pool8','pool12') if a.pool_directory else ()):
            if a.pool_poison_check:
                out.fill_(float('nan'));final.fill_(float('nan'));workspace.fill_(0xa5)
            run(mode)
            assert raw_equal(out.cpu(),bridge_outputs['dgl']),(mode,'output')
            assert raw_equal(state_snapshot(),bridge_states['dgl']),(mode,'state')
            current=prepared_suffix(mode)
            if producer_suffix is not None:assert raw_equal(current,producer_suffix),'pool score/factor suffix mismatch'
            producer_suffix=current
        if a.pool_schedule_directory:
            for mode in ['pool12_full','pool12_ho','pool12_h']+(['pool12_lag'] if a.pool_lag else []):
                if a.pool_poison_check:
                    out.fill_(float('nan'));final.fill_(float('nan'));workspace.fill_(0xa5)
                run(mode)
                assert raw_equal(state_snapshot(),bridge_states['dgl']),(mode,'state')
                if mode!='pool12_h':assert raw_equal(out.cpu(),bridge_outputs['dgl']),(mode,'output')
                if mode in ('pool12_full','pool12_lag'):
                    assert raw_equal(prepared_suffix(mode),producer_suffix),(mode,'prepared fields')
                snapshot_trace(mode)
        if a.fixed8_directory:
            for mode in ('fixed8_full','fixed8_lag','fixed8_ho','fixed8_h','fixed8_lag_ho','fixed8_lag_h'):
                if a.pool_poison_check:
                    out.fill_(float('nan'));final.fill_(float('nan'));workspace.fill_(0xa5)
                run(mode)
                assert raw_equal(state_snapshot(),bridge_states['dgl']),(mode,'state')
                if not mode.endswith('_h'):assert raw_equal(out.cpu(),bridge_outputs['dgl']),(mode,'output')
                if mode in ('fixed8_full','fixed8_lag'):
                    current=prepared_suffix(mode)
                    if producer_suffix is not None:assert raw_equal(current,producer_suffix),(mode,'prepared fields')
                    producer_suffix=current
                if a.fixed8_trace:snapshot_trace(mode)
    words[6]=int(a.timing_final_state)
    timing_tiling=torch.tensor(words,dtype=torch.uint64).view(torch.uint8).npu()
    argv[11]=timing_tiling.data_ptr()
    current_tiling=timing_tiling
    if a.pool_directory:
        pool_words=words.copy();pool_words[10]=20
        pool_tiling=torch.tensor(pool_words,dtype=torch.uint64).view(torch.uint8).npu()
    samples={};timing_windows=[]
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
    if a.pool_directory:measured_modes=['full','bridge_dgl_full','pool8','pool12','pool8','bridge_dgl_full','full']
    if a.pool_reverse:
        assert a.pool_directory
        measured_modes=['pool12','full','pool8','bridge_dgl_full','pool8','full','pool12']
    if a.pool_diagnostic:
        assert a.pool_schedule_directory
        measured_modes=['pool12','pool12_full','pool12_ho','pool12_h','pool12']
    if a.fixed8_compare:
        assert a.fixed8_directory
        measured_modes=['bridge_dgl_full','fixed8_full','fixed8_lag','fixed8_full','bridge_dgl_full','fixed8_ho','fixed8_lag_ho','fixed8_h','fixed8_lag_h']
        if a.lag_reverse:measured_modes=['fixed8_lag','fixed8_full','bridge_dgl_full','fixed8_full','fixed8_lag','fixed8_ho','fixed8_lag_ho','fixed8_h','fixed8_lag_h']
    if a.prepare_batch_compare:
        assert a.fixed8_directory
        measured_modes=['bridge_dgl_full','fixed8_full','bridge_dgl_full']
        if a.lag_reverse:measured_modes=['fixed8_full','bridge_dgl_full','fixed8_full']
    if a.prepare_service_trace:
        assert a.bridge_production
        measured_modes=['bridge_dgl_production','bridge_dgl_full','bridge_dgl_production']
    if a.prepare_model_compare:
        assert a.prepare_candidate_directory
        baseline='full' if a.prepare_route=='old' else f'bridge_{a.prepare_route}_full'
        measured_modes=[baseline,'batch_full',baseline]
        if a.lag_reverse:measured_modes=['batch_full',baseline,'batch_full']
        if a.prepare_best_reference:
            assert a.pool_directory
            measured_modes+=['pool12']
    if a.pool_lag_compare:
        assert a.pool_lag
        measured_modes=['pool12','pool12_full','pool12_lag','pool12_full','pool12','pool12_ho','pool12_h']
        if a.lag_reverse:measured_modes=['pool12_lag','pool12_full','pool12','pool12_full','pool12_lag','pool12_ho','pool12_h']
    if a.selected_full:
        assert a.selected_full in functions and (a.selected_full=='full' or a.selected_full.endswith('_full') or a.selected_full=='pool12')
        measured_modes=[a.selected_full]
    if a.operand_ready_directory:
        base='batch_full' if a.prepare_candidate_directory else 'full' if a.prepare_route=='old' else f'bridge_{a.prepare_route}_full'
        ho='ho' if a.prepare_route=='old' else f'bridge_{a.prepare_route}_ho'
        hh='h' if a.prepare_route=='old' else f'bridge_{a.prepare_route}_h'
        if a.g3_baseline_directory:base,ho,hh='accepted_full','accepted_ho','accepted_h'
        if a.g4_baseline_directory:base,ho,hh='current_full','current_ho','current_h'
        measured_modes=[base,'g4_full',base,ho,'g4_ho',hh,'g4_h']
        if a.lag_reverse:measured_modes=['g4_full',base,'g4_full','g4_ho',ho,'g4_h',hh]
        if a.slot_control_directory:
            measured_modes.insert(1,'c1_full');measured_modes.insert(5,'c1_ho');measured_modes.insert(8,'c1_h')
        if a.source_control_directory:
            measured_modes.insert(1,'source_full');measured_modes.insert(6,'source_ho');measured_modes.insert(10,'source_h')
    if a.trace_off_directory:
        assert a.g5_trace and not a.score_dump_directory
        measured_modes=['notrace_full','g4_full','notrace_full']
    for mode in measured_modes:
        window_begin=time.monotonic()
        for _ in range(2): run(mode)
        key=mode if mode not in samples else mode+'_again'
        samples[key]=[run(mode) for _ in range(a.repeat)]
        timing_windows.append(dict(mode=key,begin_monotonic=window_begin,end_monotonic=time.monotonic()))
        if mode.startswith('bridge_') and mode.endswith('_full'):
            assert raw_equal(out.cpu(),bridge_outputs[mode.split('_')[1]]),(mode,'timed output mismatch')
        if mode in ('full','ho','baseline','bulk_full','bulk_ho','slot_full','slot_ho'):
            assert raw_equal(out.cpu(),reference), (mode,'timed-scope output mismatch')
        if mode.startswith('pool') and mode!='pool12_h':
            assert raw_equal(out.cpu(),bridge_outputs['dgl']),(mode,'timed-scope output mismatch')
        if mode.startswith('fixed8_') and not mode.endswith('_h'):
            assert raw_equal(out.cpu(),bridge_outputs['dgl']),(mode,'timed-scope output mismatch')
        if mode in ('g4_full','g4_ho','current_full','current_ho','c1_full','c1_ho','source_full','source_ho'):assert raw_equal(out.cpu(),expected_output),(mode,'timed output')
        if mode=='batch_full':assert raw_equal(out.cpu(),expected_output),'batched timed output'
    result=dict(tokens=t,heads=h,cu=cu,quartet=a.quartet,initial=a.initial,weak_gate_stress=a.weak_gate_stress,loaded_objects=loaded_objects,
                queried_cores=queried_cores,
                physical_device_selector=os.getenv('ASCEND_RT_VISIBLE_DEVICES'),device_name=torch.npu.get_device_name(0),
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
                timing_windows=timing_windows,
                prepare_only_wall_us=samples.get('prepare'))
    if trace_enabled:
        result['trace_files']=trace_files
        result['slot_trace_files']=slot_trace_files
        result['supply_trace_files']=supply_trace_files
        result['pool_causal_trace_files']=pool_causal_trace_files
        if a.pool_causal_trace:result['pool_trace_bytes']=trace_bytes;result['pool_causal_schema']=3
        result['trace_layout_version']=2
        if a.slot_directory:result['slot_trace_observation_version']=2
        if a.fixed8_trace:result['fixed8_trace_schema']=2
        result['timing_status']='instrumented diagnostic wall only'
    if a.bridge_directory:
        result['bridge_bytewise']=bridge_bytewise
        result['bridge_configs']=a.bridge_configs
        result['bridge_trace_matches_production']=bool(a.bridge_production)
    if a.pool_directory:
        result['pool_output_state_bytewise']=True;result['pool_blocks']=20
        result['pool_prepared_suffix_bytewise']=True;result['pool_suffix_chunks']=t//32-suffix_begin
        result['pool_poison_check']=a.pool_poison_check
        result['pool_schedule_bytewise']=bool(a.pool_schedule_directory)
    if a.fixed8_directory:result['fixed8_output_state_prepared_bytewise']=True
    if a.prepare_service_trace:
        assert a.supply_trace and a.bridge_trace
        result['prepare_service_trace_schema']=1
        result['prepare_service_suffix_bytewise']=True
    if a.prepare_candidate_directory:
        result['prepare_route']=a.prepare_route;result['prepare_output_state_bytewise']=True
        result['prepare_full_stream_bytewise']=True;result['prepare_stream_records']=t//32*h
    if a.operand_ready_directory:
        result['g4_output_state_bytewise']=True;result['g4_full_stream_bytewise']=True
        if a.score_dump_directory:result['full_T_score_uint8_hashes']=score_hashes;result['full_T_score_bytes']=trace_bytes
        result['g5_key']=a.g5_key;result['g4_config']=a.operand_ready_config;result['g4_added_epoch_bytes']=0
        result['g4_factor_prefetch']=not a.no_factor_prefetch
        if a.g5_trace:result['g5_trace_bytes']=trace_bytes;result['g5_trace_schema']=2;result['g5_trace_ring_suffix_bytewise']=True
        if a.g4_trace:result['g4_trace_bytes']=trace_bytes;result['g4_trace_schema']=1;result['g4_trace_ring_suffix_bytewise']=True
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
        c64_begin=time.monotonic()
        for _ in range(2):c64_correctness=baseline()
        torch.npu.synchronize()
        c64_output=c64_correctness[0].cpu().clone()
        values=[]
        for _ in range(a.repeat):
            at=time.perf_counter_ns(); baseline(); torch.npu.synchronize()
            values.append((time.perf_counter_ns()-at)/1000)
        result['c64_wall_us']=values
        result['timing_windows'].append(dict(mode='c64_full',begin_monotonic=c64_begin,end_monotonic=time.monotonic()))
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
            if a.pool_directory:
                result['pool_precision']={mode:dict(equal_to_dgl=True,**result['bridge_precision']['dgl']) for mode in ('pool8','pool12')}
            if a.prepare_candidate_directory:
                result['prepare_precision']=(dict(output=result['fp64_output'],state=result['fp64_state'],
                    mixed_output=result['mixed_original_output'],mixed_state_auxiliary=result['mixed_original_state_auxiliary'])
                    if a.prepare_route=='old' else result['bridge_precision'][a.prepare_route])
            result['precision_status']='original mixed_tolerance_bm comparator; state extra diagnostic; no ATK runner'

    a.result.write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__': main()
