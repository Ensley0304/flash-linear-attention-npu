#!/usr/bin/env python3
"""Guarded private full-forward sparse wait diagnostics, never formal speed data."""
import argparse,ctypes as ct,json,os,re,subprocess,sys,time
from pathlib import Path
from selected_contract import ROOT
from validate_public_native import tensor_sha,file_sha

def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('matrix','build','expected-package','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    selector=int(os.environ['ASCEND_RT_VISIBLE_DEVICES']);assert selector not in (0,13)
    assert os.environ['OMP_NUM_THREADS']==os.environ['MKL_NUM_THREADS']=='1'
    def pids():
        s=subprocess.check_output(['npu-smi','info','-t','proc-mem','-i',str(selector//2),'-c',str(selector%2)],text=True)
        return [int(v) for v in re.findall(r'Process id:\s*(\d+)',s)]
    assert not pids(),'occupied before imports; no context opened'
    import torch,torch_npu,fla_npu
    assert Path(fla_npu.__file__).resolve().parent==a.expected_package.resolve()
    from fla_npu.ops.ascendc import chunk_kda_fwd
    def mark(stage):write(a.output/'status.json',dict(stage=stage,PID=os.getpid(),starttick=Path('/proc/self/stat').read_text().split(') ')[1].split()[19],physical_chip=selector))
    torch.set_num_threads(1);time.sleep(3);assert not pids();mark('before SetDevice');torch.npu.set_device(0);mark('load original tensors')
    acl=ct.CDLL('libascendcl.so');acl.aclrtSetOpExecuteTimeOutWithMs.argtypes=[ct.c_uint32]
    assert acl.aclrtSetOpExecuteTimeOutWithMs(30000)==0
    matrix=json.loads(a.matrix.read_text());assert len(matrix)==1;case=matrix[0]
    assert (case['heads'],case['tokens'],case['cu'])==(8,131072,[0,16384,49152,131072])
    source=Path(case['golden_context']);receipt=json.loads(source.with_name('result.json').read_text())
    assert receipt['precision_pass'] and receipt['fresh_original_FP64'] and receipt['roundtrip_storage_verified']
    assert file_sha(source)==receipt['actual_golden_file_sha256']==case['golden_context_sha256']
    ctx=torch.load(source,map_location='cpu',weights_only=False);bank=Path(ctx['raw_input_bank'])
    assert file_sha(bank)==receipt['raw_input_bank_sha256']
    raw=torch.load(bank,map_location='cpu',weights_only=False)['raw_inputs'];names=('q','k','v','g','beta','alog','dt')
    raw_sha={n:tensor_sha(v) for n,v in zip(names,raw)};assert raw_sha==ctx['input_sha256']==receipt['input_sha256']
    device=[v.npu() for v in raw];assert {n:tensor_sha(v.cpu()) for n,v in zip(names,device)}==raw_sha
    expected=ctx['actual_output'];golden=ctx['golden_output']
    sys.path.insert(0,str(ROOT/'tests'));from kda_mixed_tolerance import comparator
    compare,rule=comparator(ROOT/'tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json')
    assert rule['sha256']=='a817e2281cc4b541481ca9f943ff3d2359d71a2866072ae510e71631f37e3ab2'
    lib=ct.CDLL(str(a.build/'librole_probe.so'));lib.replay_load.argtypes=[ct.c_char_p,ct.c_char_p,ct.POINTER(ct.c_void_p),ct.POINTER(ct.c_void_p)]
    lib.replay_launch_sync.argtypes=[ct.c_void_p,ct.c_uint32,ct.c_void_p,ct.POINTER(ct.c_void_p)]
    class Caps(ct.Structure):_fields_=[(n,ct.c_uint64) for n in ('arch','aic','aiv','ub','l1','l0a','l0b','l0c')]
    actual=Caps(2201,20,40,196352,524032,65536,65536,131072)
    # Capacities match the saved actual PlatformAscendC GetCoreMemSize receipt.
    # The bridge independently checks current ACL AIC/AIV before using shared tiling.
    cu_host=(ct.c_int64*4)(*case['cu']);packet=(ct.c_uint8*168)();workspace_bytes=ct.c_uint64();blocks=ct.c_uint32()
    lib.role_make_config.argtypes=[ct.POINTER(ct.c_int64),ct.c_uint64,ct.POINTER(Caps),ct.c_void_p,ct.POINTER(ct.c_uint64),ct.POINTER(ct.c_uint32)]
    assert lib.role_make_config(cu_host,4,ct.byref(actual),packet,ct.byref(workspace_bytes),ct.byref(blocks))==0
    assert blocks.value==20 and workspace_bytes.value==20880896
    config=torch.tensor(list(bytes(packet)),dtype=torch.uint8).npu();cu=torch.tensor(case['cu'],dtype=torch.int64).npu()
    sync=ct.c_void_p();acl.aclrtGetHardwareSyncAddr.argtypes=[ct.POINTER(ct.c_void_p)]
    assert acl.aclrtGetHardwareSyncAddr(ct.byref(sync))==0
    entries={};proof=json.loads((a.build/'build-proof.json').read_text())
    for row in proof['objects']:
        binary=Path(row['path']);assert file_sha(binary)==row['sha256']
        handle=ct.c_void_p();fn=ct.c_void_p();assert lib.replay_load(str(binary).encode(),row['entry'].encode(),ct.byref(handle),ct.byref(fn))==0
        entries[row['mode']]=(handle,fn)
    assert file_sha(a.build/'librole_probe.so')==proof['bridge']['sha256']
    sentinel=-77123;output_storage=torch.full((expected.numel()+512,),-217.,dtype=expected.dtype).npu()
    output=output_storage[256:-256].view(expected.shape)
    workspace_storage=torch.full((workspace_bytes.value+1024,),0xa5,dtype=torch.uint8).npu();workspace=workspace_storage[512:-512]
    stats_storage=torch.full((60*512+128,),sentinel,dtype=torch.int64).npu();stats=stats_storage[64:-64].view(60,512)
    assert workspace.data_ptr()%512==0 and stats.data_ptr()%512==0
    args=(ct.c_void_p*14)(*[v.data_ptr() for v in device],0,workspace.data_ptr(),output.data_ptr(),stats.data_ptr(),config.data_ptr(),cu.data_ptr(),sync.value)
    kwargs=dict(layout='BSND',initial_state=None,output_final_state=False,cu_seqlens=case['cu'],chunk_indices=None,
        safe_gate=True,lower_bound=-5.,use_gate_in_kernel=True,A_log=device[5],dt_bias=device[6],disable_recompute=False,
        return_intermediate_states=False,state_v_first=False,epsilon=1e-6,use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,allow_neg_eigval=False,use_exp2=True)
    os.environ['KDA_C32_CORE_MODE']='core';os.environ['KDA_C32_ACTIVE_AIC']='20';os.environ['KDA_A3_C32_NATIVE']='1'
    calls=[];records=[];outputs={};equal=lambda x,y:torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    def call(mode,label):
        assert all(pid==os.getpid() for pid in pids())
        torch.npu.synchronize();start=time.monotonic();unix=time.time_ns();timer=time.perf_counter_ns()
        if mode=='public':result=chunk_kda_fwd(*device[:5],128**-.5,32,**kwargs)[0]
        else:
            status=lib.replay_launch_sync(entries[mode][1],20,torch.npu.current_stream().npu_stream,args);assert status==0,status
            result=output
        torch.npu.synchronize();wall=(time.perf_counter_ns()-timer)/1000
        calls.append(dict(label=label,mode=mode,begin_monotonic=start,end_monotonic=time.monotonic(),begin_unix_ns=unix,end_unix_ns=time.time_ns(),wall_us=wall))
        return result
    # Independent public production controls enclose off / trace / off. All calls retained.
    for group,mode in enumerate(('public','off','trace','off','public')):
        mark(f'group-{group}-{mode}')
        if mode!='public':
            output.fill_(float('nan') if group==1 else 123.);workspace.fill_(0xa5 if group==1 else 0x5a);stats.fill_(sentinel)
        for j in range(7):
            value=call(mode,f'group-{group}-'+('warm-' if j<2 else 'sample-')+str(j if j<2 else j-2))
            if mode!='public':
                s=stats_storage.cpu();physical=s[64:-64].view(60,32,16)
                rows=physical[:,:24,:4].contiguous().view(60,96)
                # Preserve actual bytes before any diagnostic-schema assertion.
                torch.save(dict(call=calls[-1],stats_storage=s),a.output/f'stats-call-{len(calls)-1}.pt')
                assert torch.all(s[:64]==sentinel) and torch.all(s[-64:]==sentinel)
                assert torch.all(physical[:,:24,4:]==sentinel) and torch.all(physical[:,24:,:]==sentinel)
                assert torch.all(rows[:,0]==0x4b4441333250524f) and torch.all(rows[:,1]==1)
                assert rows[:,3].tolist()==list(range(20))+list(range(40))
                assert rows[:,7].tolist()==[1]*4+[2]*16+[3]*40,rows[:,7].tolist()
                assert rows[:,8].tolist()==[8192]*4+[2560]*8+[1536]*8+[820]*8+[819]*32
                assert torch.all(rows[:,15]==int(mode=='trace'))
                records.append(dict(call_index=len(calls)-1,stats=rows))
        actual_output=value.cpu();assert equal(actual_output,expected),'private/public diagnostic output differs from accepted frozen output bytes'
        assert torch.isfinite(actual_output).all()
        assert compare(actual_output,golden,'attention')['result']
        if mode!='public':
            outputs[str(group)+'-'+mode]=actual_output
            guard=output_storage.cpu();assert torch.all(guard[:256]==-217.) and torch.all(guard[-256:]==-217.)
            guard=workspace_storage.cpu();assert torch.all(guard[:512]==0xa5) and torch.all(guard[-512:]==0xa5)
        print('ROLE_PROBE_GROUP',group,mode,flush=True)
    assert {n:tensor_sha(v.cpu()) for n,v in zip(names,device)}==raw_sha
    tensors=a.output/'actual-diagnostics.pt';torch.save(dict(case=case,stats=records,outputs=outputs,input_sha256=raw_sha),tensors)
    saved=torch.load(tensors,map_location='cpu',weights_only=False)
    assert all(equal(saved['outputs'][k],v) for k,v in outputs.items())
    assert all(torch.equal(x['stats'],y['stats']) for x,y in zip(records,saved['stats']))
    mapped={line.split()[-1]:None for line in Path('/proc/self/maps').read_text().splitlines() if '/fla_npu/' in line or 'librole_probe.so' in line}
    mapped={k:file_sha(k) for k in mapped if Path(k).is_file()}
    write(a.output/'result.json',dict(case=case,precision_pass=True,attention_uint8_equal_frozen_S1=True,
        output_nonfinite=0,all_output_workspace_stats_guards_unchanged=True,reused_original_FP64=True,fresh_original_FP64=False,
        original_rule=rule,source_context=str(source),source_context_sha256=file_sha(source),raw_input_bank=str(bank),raw_input_bank_sha256=file_sha(bank),
        input_sha256=raw_sha,tensor_file_sha256=file_sha(tensors),output_storage_sha256={k:tensor_sha(v) for k,v in outputs.items()},
        private_build=proof,packet_hex=bytes(packet).hex(),workspace_bytes=workspace_bytes.value,blocks=blocks.value,calls=calls,
        PID=os.getpid(),starttick=Path('/proc/self/stat').read_text().split(') ')[1].split()[19],physical_chip=selector,
        mapped_libraries=mapped,formal_performance=False,clock_unit='GetSystemCycle raw ticks; no core-frequency conversion',
        sampling='each wait: chunk<2 or chunk%64==0; call count includes unsampled waits; max is sampled maximum',
        python_executable=sys.executable,torch=torch.__version__,torch_npu=torch_npu.__version__))
    mark('unload private binaries')
    acl.aclrtBinaryUnLoad.argtypes=[ct.c_void_p];acl.aclrtBinaryUnLoad.restype=ct.c_int
    for handle,fn in entries.values():assert acl.aclrtBinaryUnLoad(handle)==0
    mark('complete');print('ROLE_PROBE_APPLICATION_COMPLETE',flush=True);time.sleep(3)
if __name__=='__main__':main()
