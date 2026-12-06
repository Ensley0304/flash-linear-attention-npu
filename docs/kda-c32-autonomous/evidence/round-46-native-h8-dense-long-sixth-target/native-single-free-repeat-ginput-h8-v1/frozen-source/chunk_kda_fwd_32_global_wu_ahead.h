// Independent lookahead candidate; the validated serial GlobalWu source is unchanged.
#pragma once
#include "chunk_kda_fwd_32_global_wu.h"
#ifndef KDA_GLOBAL_WU_SCORE_DISTANCE
#define KDA_GLOBAL_WU_SCORE_DISTANCE 1
#endif
#ifndef KDA_GLOBAL_WU_SCORE_OPPORTUNISTIC
#define KDA_GLOBAL_WU_SCORE_OPPORTUNISTIC false
#endif
static_assert(KDA_GLOBAL_WU_SCORE_DISTANCE>=1 && KDA_GLOBAL_WU_SCORE_DISTANCE<=6);
namespace KdaForward::Arch22::Chunk32::GlobalWuAhead {
using namespace GlobalWu;
#if defined(__DAV_C220_CUBE__)
template<uint32_t Heads>
__aicore__ inline void ScoreJob(GM_ADDR workspace,GM_ADDR flags,uint32_t job,uint32_t ordinal,
    AscendC::LocalTensor<bfloat16_t> nz,AscendC::LocalTensor<bfloat16_t> aa,
    AscendC::LocalTensor<bfloat16_t> bb,AscendC::LocalTensor<float> cc,AscendC::TEventID publish){
    const uint32_t head=job%Heads,chunk=job/Heads,slot=chunk%4,epoch=chunk/4+1,pb=(ordinal&1U)*PFieldBytes/2;
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    GM_ADDR rec=workspace+uint64_t(head)*HeadBytes+slot*WuRecordBytes;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
    PcWaitEpoch(PcFactorEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands),epoch);
    LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
    ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
    AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands+1),int32_t(epoch));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
template<uint32_t Heads,uint32_t Producers>
__aicore__ inline void ProduceCubeAhead(GM_ADDR workspace,uint32_t chunks){
    const uint32_t group=Repair::Group();GM_ADDR flags=workspace+Flags(Heads);
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    auto publish=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    constexpr uint32_t limit=(PcSlots-1)*Heads/Producers;
    constexpr uint32_t distance=KDA_GLOBAL_WU_SCORE_DISTANCE<limit?KDA_GLOBAL_WU_SCORE_DISTANCE:limit;
    uint32_t nextScore=0;
    if constexpr(distance>1 && !KDA_GLOBAL_WU_SCORE_OPPORTUNISTIC){
        for(uint32_t i=0;i<distance && group+Producers*i<Heads*chunks;++i)
            ScoreJob<Heads>(workspace,flags,group+Producers*i,i,nz,aa,bb,cc,publish);
    }
    for(uint32_t job=group,n=0;job<Heads*chunks;job+=Producers,++n){
        const uint32_t head=job%Heads,chunk=job/Heads,slot=chunk%4,epoch=chunk/4+1,bank=n&1U;
        GM_ADDR rec=workspace+uint64_t(head)*HeadBytes+slot*WuRecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
        const uint32_t pb=bank*PFieldBytes/2;
        if constexpr(distance>0 && KDA_GLOBAL_WU_SCORE_OPPORTUNISTIC){
            // Current work can block only on its own factors. A speculative
            // future credit must never postpone an already-ready current W/U.
            if(nextScore==n){ScoreJob<Heads>(workspace,flags,job,n,nz,aa,bb,cc,publish);++nextScore;}
            while(nextScore<=n+distance && group+Producers*nextScore<Heads*chunks){
                const uint32_t future=group+Producers*nextScore,fh=future%Heads,fc=future/Heads;
                if(AscendC::ReadGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*Heads*Bands,fc%4,2*fh*Bands))<int32_t(fc/4+1))break;
                ScoreJob<Heads>(workspace,flags,future,nextScore,nz,aa,bb,cc,publish);++nextScore;
            }
        }else if constexpr(distance==1){
            if(n==0)ScoreJob<Heads>(workspace,flags,job,n,nz,aa,bb,cc,publish);
            // The next lease can depend only on a chunk strictly before this
            // current chunk. P>=4H uses the safe serial fallback instead.
            if(job+Producers<Heads*chunks)ScoreJob<Heads>(workspace,flags,job+Producers,n+1,nz,aa,bb,cc,publish);
        }else if constexpr(distance>1){
            // Score bank reuse follows actual FIX_S retirement, not queue
            // depth. W/U L1 fields remain disjoint from these score banks.
            if(job+Producers*distance<Heads*chunks)
                ScoreJob<Heads>(workspace,flags,job+Producers*distance,n+distance,nz,aa,bb,cc,publish);
        }else{
            PcWaitEpoch(PcFactorEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands),epoch);
            LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
            ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
            AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands+1),int32_t(epoch));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
        PcWaitEpoch(GammaEpoch(workspace,Heads,head,slot),epoch);
        const uint32_t mb=bank*KiB;
        AscendC::GlobalTensor<bfloat16_t> wuW;AscendC::GlobalTensor<float> wuU,dummy;
        wuW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec+WuWField));
        wuU.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+WuUField));dummy.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+D));
        AscendC::Nd2NzParams small{};small.ndNum=1;small.nValue=32;small.dValue=32;small.srcDValue=32;small.dstNzNStride=1;small.dstNzC0Stride=32;
        if constexpr(KDA_NATIVE_WU_M_BETA){
            if constexpr(KDA_NATIVE_WU_CUBE_Y){
                AscendC::DataCopy(nz[ML1/2+mb],record[D/2+1024],small);
                AscendC::DataCopy(nz[AL1/2+mb],record[D/2],small);
            }else AscendC::DataCopy(nz[ML1/2+mb],record[D/2],small);
            LoadProjectFactor32(nz[KplusL1/2+pb],record[KplusP/2]);
        }else{
            AscendC::DataCopy(nz[ML1/2+mb],record[MA/2],small);
            LoadProjectFactor32(nz[KplusL1/2+pb],record[D/2]);
        }
        LoadProjectFactor32(nz[CcorrL1/2+pb],record[Ccorr/2]);
        WuProduct32<false>(nz[ML1/2+mb],nz[KplusL1/2+pb],aa,bb,cc[Short1L0C/4],dummy,wuW,true);
        if constexpr(KDA_NATIVE_WU_CUBE_Y){
            AscendC::GlobalTensor<bfloat16_t> ub;ub.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec+WuUField));
            WuProduct32<false>(nz[AL1/2+mb],nz[CcorrL1/2+pb],aa,bb,cc[Short1L0C/4],dummy,ub,true);
        }else WuProduct32(nz[ML1/2+mb],nz[CcorrL1/2+pb],aa,bb,cc[Short1L0C/4],wuU,wuW,false);

        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
        AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(publish);
}
#endif
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,
    GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu){
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const uint32_t heads=uint32_t(cfg->heads);
    NativeWuResident::Initialize(workspace,heads);
#if defined(__DAV_C220_VEC__)
    StateVector(initial,workspace,final,config,false);
#endif
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    if(Repair::Group()<20-heads*Bands){
        if(heads==4)ProduceCubeAhead<4,20-4*Bands>(workspace,uint32_t(cfg->chunks));
        else ProduceCubeAhead<8,20-8*Bands>(workspace,uint32_t(cfg->chunks));
    }else ConsumeCube(v,initial,workspace,output,final,config,cu);
#elif defined(__DAV_C220_VEC__)
    ProduceVector(q,k,v,g,beta,alog,dt,workspace,heads,uint32_t(cfg->chunks));
#endif
    // Only the correctness/explicit auxiliary interface requires final export.
    // Model export=false has neither an auxiliary write nor this barrier.
    if(cfg->exportState){
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        StateVector(initial,workspace,final,config,true);
#endif
    }
}
}
