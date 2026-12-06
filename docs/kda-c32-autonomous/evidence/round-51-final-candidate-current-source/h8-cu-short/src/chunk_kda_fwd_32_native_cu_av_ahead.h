// Complete online Native AV-role forward with opportunistic two-job S0 lookahead.
#pragma once
#include "chunk_kda_fwd_32_native_cu_av_roles.h"
namespace KdaForward::Arch22::Chunk32::NativeCuAvAhead {
using namespace NativeCuAvRoles;
static_assert(!KDA_NATIVE_TRACE);
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PrepareOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> qg,AscendC::GlobalTensor<bfloat16_t> kg,
    AscendC::GlobalTensor<float> gg,AscendC::GlobalTensor<float> bg,
    AscendC::GlobalTensor<float> ag,AscendC::GlobalTensor<float> dg,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank){
    const auto j=CuSplitSchedule::Decode(f,firstCut,shortChunks);
    const uint32_t head=j.head,chunk=j.chunk,task=j.task,local=j.local,slot=local%4,epoch=local/4+1;
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> meta,score;
    GM_ADDR flags=workspace+Flags(8);
    GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+4*RecordBytes+slot*PcMetadataBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PrepareFactorsGlobal(ub,qg,kg,gg,bg,ag,dg,record,meta,workspace,flags,8,head,chunk,bank,task,local);
    AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,8,task,slot),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void SolveOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank){
    const auto j=CuSplitSchedule::Decode(f,firstCut,shortChunks);
    const uint32_t task=j.task,local=j.local,slot=local%4,epoch=local/4+1;
    GM_ADDR flags=workspace+Flags(8);GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PcWaitEpoch(PcSolveEpochPtr(flags,2*Tasks,slot,2*task+1),epoch);
    constexpr uint32_t x=WorkUb;
    auto betas=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto scores=ub.GetWithOffset<float>(2048,x),inverse=ub.GetWithOffset<float>(1024,x+8*KiB),lower=ub.GetWithOffset<float>(1024,x+12*KiB);
    auto neg=ub.GetWithOffset<float>(32,x+16*KiB),row=ub.GetWithOffset<float>(32,x+16*KiB+128);
    auto index=ub.GetWithOffset<int32_t>(32,x+16*KiB+256),indices=ub.GetWithOffset<int32_t>(1024,x+20*KiB);
    auto gathered=ub.GetWithOffset<float>(1024,x+24*KiB),coeff=ub.GetWithOffset<float>(7936,x+28*KiB);
    auto mo=ub.GetWithOffset<bfloat16_t>(1024,x+60*KiB),ao=ub.GetWithOffset<bfloat16_t>(1024,x+62*KiB);
    AscendC::DataCopy(scores,score,2048);SolveScore32(scores,betas,inverse,lower,coeff,row,index,indices,gathered,neg,mo,ao);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[MA/2],mo,1024);AscendC::DataCopy(record[MA/2+1024],ao,1024);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);

    AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Tasks,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void ProduceVector(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks,uint32_t worker){
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes+8*KiB);
    auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);AscendC::Duplicate(indices,uint32_t(512),2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for(uint32_t b=0;b<8;++b)for(uint32_t r=0;r<16;++r)indices.SetValue(b*256+r*17,(b*16+r)*4);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    AscendC::GlobalTensor<bfloat16_t> qg,kg,vg,record;AscendC::GlobalTensor<float> gg,bg,ag,dg,meta,score;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
    GM_ADDR flags=workspace+Flags(8);
    bool prepared=false;
    for(uint32_t f=worker,n=0;f<8*chunks;f+=SupplyCount,++n){
        const auto j=CuSplitSchedule::Decode(f,firstCut,shortChunks);
        const uint32_t bank=n&1U;
        if(!prepared){
            if(j.local>=4)for(uint32_t lane=0;lane<2;++lane)PcWaitEpoch(PcFreeEpochPtr(flags,2*Tasks,j.local%4,2*j.task+lane),j.local/4);
            PrepareOne(ub,qg,kg,gg,bg,ag,dg,workspace,firstCut,shortChunks,f,bank);
        }
        bool nextPrepared=false;
        const uint32_t next=f+SupplyCount;
        if(next<8*chunks){
            const auto future=CuSplitSchedule::Decode(next,firstCut,shortChunks);
            bool free=true;
            if(future.local>=4)for(uint32_t lane=0;lane<2;++lane)
                free=free && AscendC::ReadGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Tasks,future.local%4,2*future.task+lane))>=int32_t(future.local/4);
            // Never block a current Solve on a future record lease.
            if(free){PrepareOne(ub,qg,kg,gg,bg,ag,dg,workspace,firstCut,shortChunks,next,bank^1U);nextPrepared=true;}
        }
        SolveOne(ub,workspace,firstCut,shortChunks,f,bank);
        prepared=nextPrepared;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,
    GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu){
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const auto* bounds=reinterpret_cast<const __gm__ uint64_t*>(cu);
    const uint32_t chunks=uint32_t(cfg->chunks),firstCut=uint32_t(bounds[1]/32),shortChunks=uint32_t(bounds[2]/32);
    if(bounds[0]!=0 || bounds[3]!=uint64_t(chunks)*32 || bounds[1]%32 || bounds[2]%32 || !CuSplitSchedule::Supported(firstCut,shortChunks,chunks))return;
    if constexpr(KDA_NATIVE_TRACE)for(uint32_t field=0;field<8;++field){
#if defined(__DAV_C220_CUBE__)
        Trace(workspace,8,field,0);
#elif defined(__DAV_C220_VEC__)
        VectorTrace(workspace,field,0);
#endif
    }
    Initialize(workspace,8);AscendC::SyncAll<false>();
    const uint32_t group=Repair::Group();
#if defined(__DAV_C220_CUBE__)
    if(group<ProducerCount)ProduceScoreCube(workspace,chunks,firstCut,shortChunks);else ConsumeCube(v,initial,workspace,output,final,config,cu);
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();const int32_t worker=CuSplitSchedule::SupplyWorker(group,lane),corrHead=CuSplitSchedule::CorrHead(group,lane);
    if(worker>=0)NativeCuAvAhead::ProduceVector(q,k,v,g,beta,alog,dt,workspace,chunks,firstCut,shortChunks,uint32_t(worker));
    else CorrectVector(v,workspace,uint32_t(corrHead),chunks,firstCut,shortChunks);
#endif
    if(cfg->exportState){
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        const int32_t corrHead=CuSplitSchedule::CorrHead(group,AscendC::GetSubBlockIdx());if(corrHead>=0)ExportVector(workspace,final,uint32_t(corrHead));
#endif
    }
}
}
