#!/usr/bin/env python3
"""Independent full H8 CU diagnostic body; frozen production math is read only."""
import argparse,hashlib,json,re
from pathlib import Path
from generate_tail_bodies import function,once,change_function
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_core_cu_cube_corr.h'
OUT=ROOT/'tests/compile/kda_c32_role_probe'

def add_argument(body):
    opening=body.index('{');close=body.rfind(')',0,opening)
    return body[:close]+',KdaC32RoleProbe::Stats<ProbeTrace>& probe'+body[close:]

def generate():
    original=SOURCE.read_text(encoding='utf-8')
    text=original.replace('CoreCuCubeCorr','RoleCuCubeCorr')
    text=once(text,'#pragma once','#pragma once\n#include "role_probe_stats.h"')
    text=text.replace('template<uint32_t ActiveAic>','template<uint32_t ActiveAic,bool ProbeTrace>')
    text=change_function(text,'SolveOne',add_argument)
    begin,_,_=function(text,'SolveOne');text=text[:begin]+'template<bool ProbeTrace>\n'+text[begin:]
    text=change_function(text,'SolveOne',lambda b:once(b,
        'PcWaitEpoch(PcSolveEpochPtr(flags,2*Tasks,slot,2*task+1),epoch);',
        'probe.template Wait<KdaC32RoleProbe::ScoreReady>(PcSolveEpochPtr(flags,2*Tasks,slot,2*task+1),epoch,task,j.chunk,slot,epoch);'))
    for name in ('ProduceVector','ProduceScoreCube','ConsumeCube'):
        text=change_function(text,name,add_argument)
    def vector(b):
        b=once(b,'const uint32_t bank=n&1U;','const uint32_t bank=n&1U;++probe.words[8];')
        b=once(b,'PcWaitEpoch(PcFreeEpochPtr(flags,2*Tasks,j.local%4,2*j.task+lane),j.local/4);',
            'probe.template Wait<KdaC32RoleProbe::RecordFree>(PcFreeEpochPtr(flags,2*Tasks,j.local%4,2*j.task+lane),j.local/4,j.task,j.chunk,j.local%4,j.local/4);')
        b=once(b,'bool free=true;','const bool sampleFuture=ProbeTrace && (future.chunk<2 || future.chunk%64==0);\n            uint64_t probeBegin=0;if(sampleFuture)probeBegin=AscendC::GetSystemCycle();\n            bool free=true;')
        b=once(b,'// Never block a current Solve on a future record lease.',
            'if(sampleFuture)probe.Future(free,AscendC::GetSystemCycle()-probeBegin);\n            // Never block a current Solve on a future record lease.')
        b=once(b,'nextPrepared=true;','nextPrepared=true;if constexpr(ProbeTrace)++probe.words[83];')
        return once(b,'SolveOne(ub,workspace,firstCut,shortChunks,f,bank);','SolveOne<ProbeTrace>(ub,workspace,firstCut,shortChunks,f,bank,probe);')
    text=change_function(text,'ProduceVector',vector)
    def score(b):
        b=once(b,'const auto j=CuSplitSchedule::Decode(f,firstCut,shortChunks);',
            'const auto j=CuSplitSchedule::Decode(f,firstCut,shortChunks);++probe.words[8];')
        return once(b,'PcWaitEpoch(PcFactorEpochPtr(flags,2*Tasks,slot,2*j.task+1),epoch);',
            'probe.template Wait<KdaC32RoleProbe::FactorInput>(PcFactorEpochPtr(flags,2*Tasks,slot,2*j.task+1),epoch,j.task,j.chunk,slot,epoch);')
    text=change_function(text,'ProduceScoreCube',score)
    def consumer(b):
        b=once(b,'const uint32_t slot=local%4,epoch=local/4+1;',
            'const uint32_t slot=local%4,epoch=local/4+1;++probe.words[8];')
        # All producer publications and actual last-reader FREE stores remain
        # at their exact original locations. Only wait calls gain local counters.
        replacements=[
          ('PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);','probe.template Wait<KdaC32RoleProbe::ConsumerFactor>(GammaEpoch(workspace,heads,task,slot),epoch,task,chunk,slot,epoch);',1),
          ('PcWaitEpoch(PcFactorEpochPtr(flags,2*Tasks,slot,2*task),epoch);','probe.template Wait<KdaC32RoleProbe::ConsumerFactor>(PcFactorEpochPtr(flags,2*Tasks,slot,2*task),epoch,task,chunk,slot,epoch);',1),
          ('PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);','probe.template Wait<KdaC32RoleProbe::GammaReady>(GammaEpoch(workspace,heads,task,slot),epoch,task,chunk,slot,epoch);',1),
          ('PcWaitEpoch(PcSolveEpochPtr(flags,2*Tasks,slot,2*task),epoch);','probe.template Wait<KdaC32RoleProbe::SolveReady>(PcSolveEpochPtr(flags,2*Tasks,slot,2*task),epoch,task,chunk,slot,epoch);',1)]
        for old,new,count in replacements:
            assert old in b,old;b=b.replace(old,new,count)
        return b
    text=change_function(text,'ConsumeCube',consumer)
    def run(b):
        b=b.replace('Initialize<ActiveAic>','Initialize<ActiveAic,ProbeTrace>')
        b=once(b,'Initialize<ActiveAic,ProbeTrace>(workspace,8);',
            'KdaC32RoleProbe::Stats<ProbeTrace> probe;probe.Begin(chunks);\n    Initialize<ActiveAic,ProbeTrace>(workspace,8);')
        b=once(b,'AscendC::SyncAll<false>();\n    const uint32_t group=',
            'probe.words[10]=AscendC::GetSystemCycle();AscendC::SyncAll<false>();\n    probe.words[11]=AscendC::GetSystemCycle();\n    const uint32_t group=')
        b=b.replace('ProduceScoreCube<ActiveAic>(workspace,chunks,firstCut,shortChunks)',
            'ProduceScoreCube<ActiveAic,ProbeTrace>(workspace,chunks,firstCut,shortChunks,probe)')
        b=b.replace('ConsumeCube<ActiveAic>(v,initial,workspace,output,final,config,cu)',
            'ConsumeCube<ActiveAic,ProbeTrace>(v,initial,workspace,output,final,config,cu,probe)')
        b=b.replace('ProduceVector<ActiveAic>(q,k,v,g,beta,alog,dt,workspace,chunks,firstCut,shortChunks,worker)',
            'ProduceVector<ActiveAic,ProbeTrace>(q,k,v,g,beta,alog,dt,workspace,chunks,firstCut,shortChunks,worker,probe)')
        return b[:-1]+'    probe.Dump(final);\n}'
    text=change_function(text,'Run',run)
    protected=r'AscendC::(?:SetFlag|WaitFlag|Fixpipe|Mmad|DataCopy|DataCopyPad|WriteGmBypassDCache|DataSyncBarrier)[^;]+;'
    assert re.findall(protected,original)==re.findall(protected,text),'mathematical/retirement API stream changed'
    assert 'PcWaitEpoch(' not in text,'unmeasured software wait remained'
    return text

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args()
    raw=generate().encode();path=OUT/'role_cu_cube_corr.h'
    if a.check:assert path.read_bytes()==raw
    else:OUT.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    print(json.dumps(dict(source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        diagnostic=str(path),diagnostic_sha256=hashlib.sha256(raw).hexdigest(),protected_API_stream_equal=True)))
if __name__=='__main__':main()
