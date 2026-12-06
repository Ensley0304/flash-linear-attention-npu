// Private complete bounded Prepare/Solve/W/U/B -> rank-state/attention pipeline.
#pragma once
#include "chunk_kda_fwd_32_wu_pool.h"
#include "chunk_kda_fwd_32_map_rank.h"
namespace KdaForward::Arch22::Chunk32::RankPool {
__aicore__ inline void Initialize(GM_ADDR workspace,uint32_t heads) {
#if defined(__DAV_C220_VEC__)
    const uint32_t group=Repair::Group(),lane=AscendC::GetSubBlockIdx();
    if(group>=20-heads*Bands) {
        const uint32_t index=2*(group-(20-heads*Bands))+lane;GM_ADDR flags=workspace+Flags(heads);
        for(uint32_t slot=0;slot<PcSlots;++slot) {
            AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*heads*Bands,slot,index),0);
            AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*heads*Bands,slot,index),0);
            AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*heads*Bands,slot,index),0);
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if(group==0) {
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto x=ub.Get<bfloat16_t>();AscendC::Duplicate(x,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for(uint32_t row=0;row<64;++row)x.SetValue(row*128+lane*64+row,static_cast<bfloat16_t>(1));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        AscendC::DataCopy(gm[lane*8192],x,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
}
#if defined(__DAV_C220_VEC__)
template<uint32_t Heads,uint32_t Producers>
__aicore__ inline void Prepare(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> alog,AscendC::GlobalTensor<float> dt,
    GM_ADDR workspace,GM_ADDR flags,uint32_t group,uint32_t lane,uint32_t ordinal)
{
    const uint32_t job=group+Producers*ordinal,head=job%Heads,chunk=job/Heads,slot=chunk%PcSlots;
    if(chunk>=PcSlots)for(uint32_t l=0;l<2*Bands;++l)PcWaitEpoch(PcFreeEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands+l),chunk/PcSlots);
    GM_ADDR base=workspace+uint64_t(head)*HeadBytes;
    AscendC::GlobalTensor<bfloat16_t> p;AscendC::GlobalTensor<float> meta;
    p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*SlotBytes));
    meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+PcSlots*SlotBytes+slot*PcMetadataBytes));
    PcPrepareOwnedFactors(ub,q,k,g,beta,alog,dt,p,meta,flags,2*Heads*Bands,2*head+lane,slot,
        chunk*32,head,Heads,ordinal&1U,chunk/PcSlots+1,VecReadyFlag(ordinal,0),0.08837890625F,-5.0F);
}
// Single owner performs the extra U rounding and sign conversion. The peer can
// remain inside future preparation; its current B join was posted beforehand.
__aicore__ inline void RoundProducts(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> record,GM_ADDR rec)
{
    auto raw=ub.GetWithOffset<bfloat16_t>(4096,WorkUb);
    auto work=ub.GetWithOffset<float>(4096,WorkUb+8*KiB);
    auto rounded=ub.GetWithOffset<bfloat16_t>(4096,WorkUb+26*KiB);
    AscendC::GlobalTensor<float> u;u.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+U));
    AscendC::DataCopy(work,u,4096);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,4096);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[Ccorr/2],rounded,4096);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::DataCopy(raw,record[KresP/2],4096);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Cast(work,raw,AscendC::RoundMode::CAST_NONE,4096);AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(work,work,-1.0f,4096);AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,4096);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[NegK/2],rounded,4096);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}
#endif
template<uint32_t Heads,uint32_t Producers>
__aicore__ inline void Produce(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,uint32_t chunks)
{
    static_assert(Heads*Bands+Producers==20);
    const uint32_t group=Repair::Group(),total=Heads*chunks,jobs=(total+Producers-1-group)/Producers;
    GM_ADDR flags=workspace+Flags(Heads);
    AscendC::TPipe pipe;AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents e;e.Init(pipe);auto publish=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes);
    AscendC::GlobalTensor<bfloat16_t> qg,kg,vg;AscendC::GlobalTensor<float> gg,bg,ag,dg;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
#endif
    for(uint32_t n=0;n<jobs;++n) {
        const uint32_t job=group+Producers*n,head=job%Heads,chunk=job/Heads,slot=chunk%PcSlots,bank=n&1U;
        GM_ADDR rec=workspace+uint64_t(head)*HeadBytes+slot*SlotBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
#if defined(__DAV_C220_CUBE__)
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(n,0));
        const uint32_t pb=bank*PFieldBytes/2;
        LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
        ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(n,0));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(Input(n));
        AscendC::Nd2NzParams m{};m.ndNum=1;m.nValue=32;m.dValue=32;m.srcDValue=32;m.dstNzNStride=1;m.dstNzC0Stride=32;
        AscendC::DataCopy(nz[ML1/2],record[MA/2],m);LoadProjectFactor32(nz[KplusL1/2],record[D/2]);LoadProjectFactor32(nz[CcorrL1/2],record[Ccorr/2]);
        StateMapFull::SmallProduct<true>(nz[ML1/2],nz[KplusL1/2],aa,bb,cc[Short1L0C/4],rec+W,e);
        StateMapFull::SmallProduct<false>(nz[ML1/2],nz[CcorrL1/2],aa,bb,cc[Short1L0C/4],rec+U,e);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(UReady(n));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(BInput(n));
        LoadProjectFactor32(nz[KresL1/2],record[KresP/2]);LoadProjectFactor32(nz[CcorrL1/2],record[Ccorr/2]);
        AscendC::GlobalTensor<float> bias;bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+B));
        MapDot128<32,true>(nz[KresL1/2],nz[CcorrL1/2],aa,bb,cc[64*KiB/4],bias,e);
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
        AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Heads*Bands,slot,2*head+bank),int32_t(chunk/PcSlots+1));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#elif defined(__DAV_C220_VEC__)
        const bool owner=lane==bank;
        if(n==0) {if(owner)Prepare<Heads,Producers>(ub,qg,kg,gg,bg,ag,dg,workspace,flags,group,lane,0);else AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(0,0));}
        // Both joins must be posted before any potentially blocking future lease.
        if(!owner) {AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(Input(n));AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(BInput(n));}
        if(owner && n+1<jobs)AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(n+1,0));
        if(!owner && n+1<jobs)Prepare<Heads,Producers>(ub,qg,kg,gg,bg,ag,dg,workspace,flags,group,lane,n+1);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(n,0));
        if(owner) {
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
            WuPoolBetaOperands(ub,vg,record,betas,chunk*32,head,Heads);
            AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(Input(n));
        }
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(UReady(n));
        if(owner) {RoundProducts(ub,record,rec);AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(BInput(n));}
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C220_CUBE__)
    e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(publish);
#endif
}
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,
    GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR unused)
{
    const auto* cfg=reinterpret_cast<const __gm__ StateMapFull::Config*>(config);const uint32_t heads=uint32_t(cfg->heads);
    Initialize(workspace,heads);AscendC::SyncAll<false>();
    if(Repair::Group()<20-heads*Bands) {
        if(heads==4)Produce<4,20-4*Bands>(q,k,v,g,beta,alog,dt,workspace,uint32_t(cfg->chunks));
        else Produce<8,20-8*Bands>(q,k,v,g,beta,alog,dt,workspace,uint32_t(cfg->chunks));
    } else StateMapFull::ConsumeRank<true>(unused,initial,workspace,output,final,config);
}
}
