#!/usr/bin/env python3
"""Actual public T=0 identity semantics, with a separately labelled live anchor.

Empty attention has no numerical values to compare with mixed_tolerance_bm.
Check its exact shape/dtype/None contract, exact initial/final-state identity,
poison and guards. A previously FP64-validated one-chunk anchor gives msprof
real data even when all tested empty attention calls contain no AIC task.
"""
import argparse,ctypes,hashlib,json,os,re,shlex,shutil,subprocess,sys,time,csv
from pathlib import Path
from selected_contract import ROOT
from validate_public_native import file_sha,tensor_sha

def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('python','expected-package','anchor-case','input-bank','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--child',action='store_true');a=p.parse_args()
    if not a.child:
        assert not a.output.exists();a.output.mkdir(parents=True)
        text=subprocess.check_output(['npu-smi','info'],text=True)
        occupied={2*int(c)+int(k) for c,k,pid in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',text,re.M)}
        selector=next((v for v in (2,4,6,8,10,12,14,1,3,5,7,9,11,15) if v not in occupied),None);assert selector is not None
        (a.output/'availability.txt').write_text(text);os.environ['ASCEND_RT_VISIBLE_DEVICES']=str(selector);os.environ['KDA_A3_C32_NATIVE']='1'
        wrapper=a.output/'python.sh';wrapper.write_text('#!/bin/bash\nexec '+shlex.quote(str(a.python))+' "$@"\n')
        command=['bash',str(wrapper),str(Path(__file__).resolve()),'--child','--python',str(a.python),'--expected-package',str(a.expected_package),'--anchor-case',str(a.anchor_case),'--input-bank',str(a.input_bank),'--output',str(a.output/'accuracy')]
        write(a.output/'launch.json',dict(command=command,selector=selector))
        sys.path.insert(0,str(ROOT/'tests'));from c32_profile_guard import collect,interference
        audit=collect(command,a.output/'profile',selector//2,selector%2,profiler_options=['--task-time=l0','--ai-core=off'])
        r=json.loads((a.output/'accuracy/result.json').read_text());foreign=interference(audit,r['calls']);assert not foreign
        write(a.output/'guard.json',dict(foreign=foreign,original_plus_minus_2seconds=True))
        paths=list((a.output/'profile').rglob('op_summary_*.csv'));assert len(paths)==1
        with paths[0].open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        assignment=[[] for c in r['calls']]
        for i,row in enumerate(rows):
            start=float(row['Task Start Time(us)']);end=start+float(row['Task Duration(us)'])
            owners=[j for j,c in enumerate(r['calls']) if c['begin_unix_ns']/1000<=start and end<=c['end_unix_ns']/1000]
            assert len(owners)==1,(i,owners);assignment[owners[0]].append(row)
        receipts=[]
        for call,part in zip(r['calls'],assignment):
            names=[row['Op Name'] for row in part]
            if call['empty']:
                assert not any(any(s in n for s in ('KdaC32','ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize')) for n in names),names
                if not call['final']:assert not part,('attention-only empty call launched work',names)
            else:
                assert len(part)==1 and 'TryKdaChunkForwardNative_KdaC32H4DenseShort' in names[0]
            receipts.append(dict(**call,task_count=len(part),task_names=names,kernel_us=sum(float(x['Task Duration(us)']) for x in part)))
        assert sum(x['task_count'] for x in receipts)==len(rows)
        write(a.output/'summary.json',dict(scope=__doc__,zero_cases=len(r['cases']),zero_public_calls=sum(c['empty'] for c in r['calls']),anchor_calls=sum(not c['empty'] for c in r['calls']),raw_task_count=len(rows),calls=receipts,guard_pass=True,all_raw_tasks_accounted=True,all_exact_empty_and_state_checks=True,no_P_H_O_for_T0=True,attention_only_T0_has_no_AIC_tasks=True,ATK=False))
        print('ZERO_PUBLIC_COMPLETE',len(r['cases']),'cases',len(rows),'raw tasks including anchor',flush=True);return
    assert not a.output.exists();a.output.mkdir(parents=True)
    (a.output/'validator.py').write_bytes(Path(__file__).read_bytes())
    for name in ('public_dynamic_canary.py','public_dynamic_rejections.py'):(a.output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    selector=int(os.environ['ASCEND_RT_VISIBLE_DEVICES']);assert selector not in (0,13)
    def busy():return bool(re.search(r'Process id:\s*\d+',subprocess.check_output(['npu-smi','info','-t','proc-mem','-i',str(selector//2),'-c',str(selector%2)],text=True)))
    assert not busy()
    import fla_npu,torch,torch_npu
    from fla_npu.ops.ascendc import chunk_kda_fwd
    assert Path(fla_npu.__file__).resolve().parent==a.expected_package.resolve();torch.set_num_threads(1)
    sys.path[:0]=[str(ROOT/'tests/atk/chunk_kda_fwd'),str(ROOT/'tests')]
    from executor_chunk_kda_fwd import _prepare_inputs
    template=next(c for c in json.loads((ROOT/'tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json').read_text()) if c['id']==508)
    prepared=[]
    for h in (4,8):
        for cu in (None,[0,0],[0,0,0,0]):
            for initial in (False,True):
                for final in (False,True):
                    spec=json.loads(template['inputs'][2]['range_values']);spec.update(B=1,H=h,HV=h,K=128,V=128,T=0,layout='BSND',chunk_size=32,seed=20261201,q_dtype='bf16',g_dtype='fp32',beta_dtype='fp32',data_profile='chunk32_fused',use_gate_in_kernel=True,safe_gate=True,lower_bound=-5.,dt_bias=True,use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,epsilon=1e-6,allow_neg_eigval=False,use_exp2=True,state_v_first=False,initial_state=initial,output_final_state=final,disable_recompute=False,return_intermediate_states=False,explicit_chunk_indices=False,cu_seqlens=','.join(map(str,cu)) if cu is not None else None,scale=128**-.5)
                    made=_prepare_inputs(spec,torch.empty(1,dtype=torch.bfloat16),torch.empty(1),high_precision=False,seed=20261201)
                    prepared.append((h,cu,initial,final,spec,made))
    begin=time.monotonic();clean=None
    while True:
        if busy():clean=None
        elif clean is None:clean=time.monotonic()
        elif time.monotonic()-clean>=3:break
        if time.monotonic()-begin>90:raise RuntimeError('bounded idle wait')
        time.sleep(.5)
    torch.npu.set_device(0);assert torch.npu.get_device_name(0)=='Ascend910_9362'
    acl=ctypes.CDLL('libascendcl.so');acl.aclrtSetOpExecuteTimeOutWithMs.argtypes=[ctypes.c_uint32];assert acl.aclrtSetOpExecuteTimeOutWithMs(30000)==0
    calls=[];cases=[];tensors=[]
    def call(raw,options,label,*,empty,final):
        begin=time.monotonic();unix=time.time_ns();timer=time.perf_counter_ns()
        value=chunk_kda_fwd(*raw[:5],128**-.5,32,**options);torch.npu.synchronize()
        calls.append(dict(label=label,empty=empty,final=final,begin_monotonic=begin,end_monotonic=time.monotonic(),begin_unix_ns=unix,end_unix_ns=time.time_ns(),wall_us=(time.perf_counter_ns()-timer)/1000))
        return value
    def options(raw,cu,initial,final):return dict(layout='BSND',initial_state=initial,output_final_state=final,cu_seqlens=cu,chunk_indices=None,safe_gate=True,lower_bound=-5.,use_gate_in_kernel=True,A_log=raw[5],dt_bias=raw[6],disable_recompute=False,return_intermediate_states=False,state_v_first=False,epsilon=1e-6,use_qk_l2norm_in_kernel=True,use_beta_sigmoid_in_kernel=True,allow_neg_eigval=False,use_exp2=True)
    anchor=json.loads((a.anchor_case/'accuracy/result.json').read_text());assert anchor['precision_pass'] and anchor['case']['heads']==4 and anchor['case']['tokens']==32
    bank=Path(anchor['raw_input_bank']);assert file_sha(bank)==anchor['raw_input_bank_sha256'];anchor_raw=[v.npu() for v in torch.load(bank,map_location='cpu',weights_only=False)['raw_inputs']]
    control_path=a.anchor_case/'accuracy/actual-and-original-golden.pt';assert file_sha(control_path)==anchor['actual_golden_file_sha256'];control=torch.load(control_path,map_location='cpu',weights_only=False)['actual_output']
    value=call(anchor_raw,options(anchor_raw,None,None,False),'positive-one-chunk-anchor',empty=False,final=False)
    equal=lambda x,y:torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))
    assert equal(value[0].cpu(),control)
    from public_dynamic_canary import check as canary
    from public_dynamic_rejections import check as rejections
    rejected=[]
    for index,(h,cu,initial,final,spec,made) in enumerate(prepared):
        raw_cpu=[made.q,made.k,made.v,made.g,made.beta,made.A_log,made.dt_bias];raw=[v.npu() for v in raw_cpu]
        assert all(equal(x.cpu(),y) for x,y in zip(raw,raw_cpu))
        init=made.initial_state.npu() if initial else None;nseq=len(cu)-1 if cu is not None else 1
        expected=torch.empty((1,0,h,128),dtype=torch.bfloat16)
        expected_state=(made.initial_state.clone() if initial else torch.zeros((nseq,h,128,128),dtype=torch.float32)) if final else None
        opts=options(raw,cu,init,final);cid=f'h{h}-cu{nseq if cu is not None else 0}-init{int(initial)}-final{int(final)}'
        for repeat in range(2):
            result=call(raw,opts,cid+'-repeat'+str(repeat),empty=True,final=final)
            assert len(result)==12 and result[-1] is init and all(v is None for v in result[2:11])
            actual=result[0].cpu();assert actual.shape==expected.shape and actual.dtype==expected.dtype and actual.numel()==0
            if final:assert equal(result[1].cpu(),expected_state)
            else:assert result[1] is None
        start=len(calls);proof=canary(torch,raw,init,cu,expected,expected_state,calls,strided=final)
        for c in calls[start:]:c.update(label=cid+'-'+c['label'],empty=True,final=final)
        if initial:assert equal(init.cpu(),made.initial_state)
        if index==0:rejected=rejections(chunk_kda_fwd,torch,raw,opts)
        cases.append(dict(id=cid,heads=h,cu=cu,initial=initial,final=final,shape=list(actual.shape),dtype=str(actual.dtype),attention_numel=0,exact_final_state=True if final else None,initial_not_mutated=True,poison_canary=proof))
        tensors.append(dict(id=cid,actual_empty_attention=actual,expected_initial=made.initial_state if initial else None,actual_final=result[1].cpu() if final else None,expected_final=expected_state))
    target=a.output/'actual-empty-and-state.pt';torch.save(tensors,target);reread=torch.load(target,map_location='cpu',weights_only=False)
    assert all(x['actual_empty_attention'].numel()==0 and (x['actual_final'] is None or equal(x['actual_final'],x['expected_final'])) for x in reread)
    maps={}
    for line in Path('/proc/self/maps').read_text().splitlines():
        path=line.split()[-1]
        if path.startswith('/') and any(v in path for v in ('fla_npu','libopapi.so')) and Path(path).is_file():maps[path]=file_sha(path)
    time.sleep(max(0.,3.-(time.monotonic()-max(c['end_monotonic'] for c in calls))))
    write(a.output/'result.json',dict(scope=__doc__,cases=cases,calls=calls,physical_chip=selector,package=str(fla_npu.__file__),mapped_libraries=maps,illegal_empty_requests=rejected,original_executor_sha256=file_sha(ROOT/'tests/atk/chunk_kda_fwd/executor_chunk_kda_fwd.py'),positive_anchor_original_FP64_receipt_sha256=file_sha(a.anchor_case/'accuracy/result.json'),actual_states_file_sha256=file_sha(target),roundtrip_exact_state_and_empty_verified=True,validator_sha256=file_sha(Path(__file__))))
    print('ZERO_EXACT_IDENTITY_PASS',len(cases),flush=True)

if __name__=='__main__':main()
