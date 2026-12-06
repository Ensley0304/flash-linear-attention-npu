// Private complete Prepare/WU -> Y=BF16(U-WH) -> Gamma/Delta L1 state pipeline.
#pragma once
#include "chunk_kda_fwd_32_wu_pool.h"
#include "chunk_kda_fwd_32_state_map.h"
#include "chunk_kda_fwd_32_repair_contract.h"
#ifndef KDA_NATIVE_VALUE_BANDS
#define KDA_NATIVE_VALUE_BANDS 1
#endif
#ifndef KDA_NATIVE_TRACE
#define KDA_NATIVE_TRACE false
#endif
#ifndef KDA_NATIVE_PACKED_GAMMA
#define KDA_NATIVE_PACKED_GAMMA false
#endif
#ifndef KDA_NATIVE_V_BATCH
#define KDA_NATIVE_V_BATCH false
#endif
#ifndef KDA_NATIVE_MERGED_READY
#define KDA_NATIVE_MERGED_READY false
#endif
#ifndef KDA_NATIVE_PACK_V
#define KDA_NATIVE_PACK_V false
#endif
#ifndef KDA_NATIVE_SINGLE_FREE
#define KDA_NATIVE_SINGLE_FREE false
#endif
#ifndef KDA_NATIVE_WU_EARLY_PROJECT
#define KDA_NATIVE_WU_EARLY_PROJECT false
#endif
#ifndef KDA_NATIVE_WU_M_BETA
#define KDA_NATIVE_WU_M_BETA false
#endif
#ifndef KDA_NATIVE_WU_PRUNE_READY
#define KDA_NATIVE_WU_PRUNE_READY false
#endif
#ifndef KDA_NATIVE_WU_CUBE_Y
#define KDA_NATIVE_WU_CUBE_Y false
#endif
namespace KdaForward::Arch22::Chunk32::NativeWuResident {
constexpr uint32_t Bands=KDA_NATIVE_VALUE_BANDS,Columns=128/Bands;
static_assert((Bands==1 || (Bands==2 && KDA_NATIVE_WU_CUBE_Y)) && KDA_NATIVE_PACKED_GAMMA && KDA_C32_Y_FULL_FIX);
static_assert(KDA_C32_SCORE_ORDER!=2 && !KDA_D_BRIDGE_BF16);
static_assert(!KDA_NATIVE_WU_CUBE_Y || (KDA_NATIVE_WU_M_BETA && KDA_NATIVE_WU_PRUNE_READY && !KDA_NATIVE_WU_EARLY_PROJECT && !KDA_NATIVE_TRACE));
constexpr uint32_t HeadBytes=WuHeadBytes;
constexpr uint32_t IdentityBytes=(KDA_NATIVE_WU_CUBE_Y?34:32)*KiB;
__aicore__ inline uint64_t Scratch(uint32_t h){return uint64_t(h)*HeadBytes;}
__aicore__ inline uint64_t Flags(uint32_t h){return Scratch(h)+uint64_t(h)*Bands*RecordBytes;}
__aicore__ inline uint64_t GammaFlags(uint32_t h){return Flags(h)+uint64_t(h)*Bands*3648;}
__aicore__ inline uint64_t Identity(uint32_t h){return GammaFlags(h)+uint64_t(h)*512;}
__aicore__ inline __gm__ int32_t* GammaEpoch(GM_ADDR w,uint32_t h,uint32_t head,uint32_t slot){return reinterpret_cast<__gm__ int32_t*>(w+GammaFlags(h)+(head*4+slot)*128);}
struct Config {uint64_t heads,chunks,dual,hasInitial,exportState,reserved;};
__aicore__ inline void Trace(GM_ADDR workspace,uint32_t heads,uint32_t field,uint64_t value){
    if constexpr(KDA_NATIVE_TRACE)AscendC::WriteGmBypassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t*>(workspace+Identity(heads)+IdentityBytes+Repair::Group()*1024+field*128),value);
}
__aicore__ inline void Initialize(GM_ADDR workspace,uint32_t heads) {
#if defined(__DAV_C220_VEC__)
    const uint32_t group=Repair::Group(),lane=AscendC::GetSubBlockIdx();
    if(group>=20-heads*Bands) {
        const uint32_t index=2*(group-(20-heads*Bands))+lane;GM_ADDR flags=workspace+Flags(heads);
        if(lane==0 && (group-(20-heads*Bands))%Bands==0)for(uint32_t slot=0;slot<4;++slot)AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,heads,(group-(20-heads*Bands))/Bands,slot),0);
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
        if constexpr(!KDA_NATIVE_PACKED_GAMMA)for(uint32_t row=0;row<64;++row)x.SetValue(row*128+lane*64+row,static_cast<bfloat16_t>(1));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        AscendC::DataCopy(gm[lane*8192],x,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        if constexpr(KDA_NATIVE_WU_CUBE_Y){
            if(lane==0){
                // Keep the first32KiB zero for Gamma; append exact I32.
                AscendC::Duplicate(x,static_cast<bfloat16_t>(0),1024);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                for(uint32_t row=0;row<32;++row)x.SetValue(row*33,static_cast<bfloat16_t>(1));
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                AscendC::DataCopy(gm[16384],x,1024);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            }
        }
    }
#endif
}
#if defined(__DAV_C220_VEC__)
// M's columns receive beta once, instead of scaling two 32x128 operands.
// Raw V and M_beta occupy disjoint UB regions; both real GM outputs retire
// before the owner posts its W/U input token. Original M/A stay intact.
__aicore__ inline void PrepareMbetaRawV(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> v,AscendC::GlobalTensor<bfloat16_t> record,
    AscendC::LocalTensor<float> beta,AscendC::LocalTensor<bfloat16_t> m,
    uint32_t token,uint32_t head,uint32_t heads){
    auto work=ub.GetWithOffset<float>(1024,WorkUb);
    auto scaled=ub.GetWithOffset<bfloat16_t>(1024,WorkUb+8*KiB);
    auto negative=ub.GetWithOffset<bfloat16_t>(1024,WorkUb+10*KiB);
    auto values=ub.GetWithOffset<bfloat16_t>(4096,WorkUb+12*KiB);
    AscendC::DataCopyParams cp{32,8,uint16_t((heads-1)*8),0};
    AscendC::DataCopy(values,v[(uint64_t(token)*heads+head)*128],cp);
    AscendC::Cast(work,m,AscendC::RoundMode::CAST_NONE,1024);AscendC::PipeBarrier<PIPE_V>();
    // FP32 rows of32, each128B=4 blocks. beta's repeat stride0 broadcasts
    // exactly the same32 columns; inactive mask lanes are never written.
    AscendC::Mul(work,work,beta,32,32,{1,1,1,4,4,0});AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(scaled,work,AscendC::RoundMode::CAST_RINT,1024);
    if constexpr(KDA_NATIVE_WU_CUBE_Y){
        AscendC::PipeBarrier<PIPE_V>();AscendC::Muls(work,work,-1.0F,1024);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(negative,work,AscendC::RoundMode::CAST_RINT,1024);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[D/2],scaled,1024);
    if constexpr(KDA_NATIVE_WU_CUBE_Y)AscendC::DataCopy(record[D/2+1024],negative,1024);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
    AscendC::DataCopy(record[Ccorr/2],values,4096);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}

template<uint32_t Heads,uint32_t Producers>
__aicore__ inline uint64_t Prepare(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,AscendC::GlobalTensor<bfloat16_t> v,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> alog,AscendC::GlobalTensor<float> dt,
    GM_ADDR workspace,GM_ADDR flags,uint32_t group,uint32_t lane,uint32_t ordinal)
{
    const uint32_t job=group+Producers*ordinal,head=job%Heads,chunk=job/Heads,slot=chunk%PcSlots;
    uint64_t before=0,waited=0;if constexpr(KDA_NATIVE_TRACE)before=AscendC::GetSystemCycle();
    if(chunk>=PcSlots)for(uint32_t l=0;l<2*Bands;l+=(KDA_NATIVE_SINGLE_FREE?2:1))PcWaitEpoch(PcFreeEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands+l),chunk/PcSlots);
    if constexpr(KDA_NATIVE_TRACE)waited=AscendC::GetSystemCycle()-before;
    GM_ADDR base=workspace+uint64_t(head)*HeadBytes;
    AscendC::GlobalTensor<bfloat16_t> p;AscendC::GlobalTensor<float> meta;
    p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*WuRecordBytes));
    meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+PcSlots*WuRecordBytes+slot*PcMetadataBytes));
    if constexpr(KDA_NATIVE_PACK_V){
        // Raw V packing is part of this FULL producer, before FactorEpoch.
        // No arithmetic or state-dependent products are moved outside launch.
        auto values=ub.GetWithOffset<bfloat16_t>(4096,VUb);
        AscendC::DataCopyParams cp{32,8,uint16_t((Heads-1)*8),0};
        AscendC::DataCopy(values,v[(uint64_t(chunk)*32*Heads+head)*128],cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::DataCopy(p[Ccorr/2],values,4096);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
    PcPrepareOwnedFactors(ub,q,k,g,beta,alog,dt,p,meta,flags,2*Heads*Bands,2*head*Bands+lane,slot,
        chunk*32,head,Heads,ordinal&1U,chunk/PcSlots+1,VecReadyFlag(ordinal,0),0.08837890625F,-5.0F);
    if constexpr(KDA_C32_SCORE_ORDER==2)PcG4FinishPending(ub,p,flags,2*Heads*Bands,slot,2*head*Bands+lane,ordinal&1U,chunk/PcSlots+1,0.08837890625F);
    // Diagonal Gamma is generated online, never uploaded by the host.
    auto raw=ub.GetWithOffset<bfloat16_t>(16384,StateUb);
    auto gamma=ub.GetWithOffset<float>(136,MetadataUb+(ordinal&1U)*2*KiB+128);
    auto rows=ub.GetWithOffset<float>(512,32*KiB);
    auto work=ub.GetWithOffset<float>(8192,WorkUb);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);
        gamma.SetValue(128,0.0F); // reserved metadata padding, never beta/gamma input
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::Gather(work,gamma,indices,0,2048);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(raw,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(p[State/2],raw,2048);
    }else{
    AscendC::GlobalTensor<bfloat16_t> id;id.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(Heads)));
    AscendC::DataCopy(raw,id,16384);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    for(uint32_t half=0;half<2;++half){
        PrepareScaledState64<128>(raw[half*8192],gamma[half*64],work,rows);
        AscendC::Cast(raw[half*8192],work,AscendC::RoundMode::CAST_RINT,8192);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(p[State/2],raw,16384);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,Heads,head,slot),int32_t(chunk/PcSlots+1));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    return waited;
}
#endif
template<uint32_t Heads,uint32_t Producers,uint32_t Consumers=Heads*Bands>
__aicore__ inline void Produce(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,uint32_t chunks)
{
    static_assert(Consumers+Producers==20);
    const uint32_t group=Repair::Group(),total=Heads*chunks,jobs=(total+Producers-1-group)/Producers;
    GM_ADDR flags=workspace+Flags(Heads);
    AscendC::TPipe pipe;AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    uint64_t begin=0,freeWait=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    auto wuPublish=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    AscendC::TEventID traceRetire{};
    uint64_t scoreCycles=0,inputCycles=0,wuCycles=0,stamp=0;
    if constexpr(KDA_NATIVE_TRACE)traceRetire=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();

#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes+(KDA_NATIVE_PACKED_GAMMA?8*KiB:0));
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);
        AscendC::Duplicate(indices,uint32_t(512),2048);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for(uint32_t b=0;b<8;++b)for(uint32_t r=0;r<16;++r)indices.SetValue(b*256+r*17,(b*16+r)*4);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    }
    AscendC::GlobalTensor<bfloat16_t> qg,kg,vg;AscendC::GlobalTensor<float> gg,bg,ag,dg;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
#endif
    for(uint32_t n=0;n<jobs;++n) {
        const uint32_t job=group+Producers*n,head=job%Heads,chunk=job/Heads,slot=chunk%PcSlots,bank=n&1U;
        GM_ADDR rec=workspace+uint64_t(head)*HeadBytes+slot*WuRecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
#if defined(__DAV_C220_CUBE__)
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(n,0));
        if constexpr(KDA_NATIVE_TRACE){
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(traceRetire));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(traceRetire));
            stamp=AscendC::GetSystemCycle();
        }
        const uint32_t pb=bank*PFieldBytes/2;
        LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
        ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(n,0));
        if constexpr(KDA_NATIVE_TRACE){
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(wuPublish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(wuPublish));
            scoreCycles+=AscendC::GetSystemCycle()-stamp;stamp=AscendC::GetSystemCycle();
        }
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(WuPoolInputFlag(n));
        if constexpr(KDA_NATIVE_TRACE){
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(traceRetire));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(traceRetire));
            inputCycles+=AscendC::GetSystemCycle()-stamp;stamp=AscendC::GetSystemCycle();
        }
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
        // Only the Cube publishes ProductsReady after both real GM FIX writes.
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(wuPublish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(wuPublish));
        if constexpr(KDA_NATIVE_TRACE)wuCycles+=AscendC::GetSystemCycle()-stamp;
        AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands+bank),int32_t(chunk/PcSlots+1));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#elif defined(__DAV_C220_VEC__)
        const bool owner=lane==bank;
        if(n==0) {if(owner)freeWait+=Prepare<Heads,Producers>(ub,qg,kg,vg,gg,bg,ag,dg,workspace,flags,group,lane,0);else AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(0,0));}
        // Peer W/U join MUST precede any potentially blocking future lease.
        if(!owner)AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(WuPoolInputFlag(n));
        if(owner && n+1<jobs)AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(n+1,0));
        if(!owner && n+1<jobs)freeWait+=Prepare<Heads,Producers>(ub,qg,kg,vg,gg,bg,ag,dg,workspace,flags,group,lane,n+1);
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
            if constexpr(KDA_NATIVE_WU_M_BETA)PrepareMbetaRawV(ub,vg,record,betas,mo,chunk*32,head,Heads);
            else WuPoolBetaOperands(ub,vg,record,betas,chunk*32,head,Heads);
            AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(WuPoolInputFlag(n));
        }
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C220_CUBE__)
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(wuPublish);
    if constexpr(KDA_NATIVE_TRACE){
        Trace(workspace,Heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,Heads,1,inputCycles);Trace(workspace,Heads,2,wuCycles);Trace(workspace,Heads,3,scoreCycles);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(traceRetire);
    }
#elif defined(__DAV_C220_VEC__)
    if constexpr(KDA_NATIVE_TRACE){Trace(workspace,Heads,6+lane,AscendC::GetSystemCycle()-begin);Trace(workspace,Heads,4+lane,freeWait);}
#endif
}

__aicore__ inline void Consume(GM_ADDR v,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu)
{
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t heads=uint32_t(cfg->heads),ordinal=Repair::Group()-(20-heads*Bands),head=ordinal/Bands,band=ordinal%Bands,chunks=uint32_t(cfg->chunks);
    const uint32_t sequences=cfg->reserved?uint32_t(cfg->reserved):1;
    const auto* boundaries=reinterpret_cast<const __gm__ uint64_t*>(cu);
    uint32_t sequence=0,endChunk=sequences>1?uint32_t(boundaries[1]/32):chunks;
    GM_ADDR scratch=workspace+Scratch(heads)+ordinal*RecordBytes;
    GM_ADDR flags=workspace+Flags(heads);
    AscendC::TPipe pipe;
    uint64_t begin=0,at=0,wf=0,wg=0,ws=0,wc=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    AscendC::GlobalTensor<bfloat16_t> state,corr,dbf,record,out;
    AscendC::GlobalTensor<float> df;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));
    dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));
    df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,144*KiB);pipe.InitBuffer(l0a,64*KiB);pipe.InitBuffer(l0b,56*KiB);pipe.InitBuffer(l0c,128*KiB);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents e;e.Init(pipe);
    auto localRead=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE1>();
    auto localWrite=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE2>();
    auto readsRetired=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(4);
    LoadProjectState128<Columns>(nz[80*KiB/2],state);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        AscendC::GlobalTensor<bfloat16_t> zero;zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        LoadProjectState128(nz[48*KiB/2],zero);
    }
    if constexpr(KDA_NATIVE_WU_CUBE_Y){
        AscendC::GlobalTensor<bfloat16_t> eye;eye.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)+32*KiB));
        AscendC::Nd2NzParams p{};p.ndNum=1;p.nValue=32;p.dValue=32;p.srcDValue=32;p.dstNzNStride=1;p.dstNzC0Stride=32;
        AscendC::DataCopy(nz[24*KiB/2],eye,p);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<32,32>(aa[24*KiB/2],nz[24*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
    }
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,80*KiB);
    auto hh=ub.GetWithOffset<float>(64*Columns,0),d=ub.GetWithOffset<float>(16*Columns,32*KiB);
    auto work=ub.GetWithOffset<float>(16*Columns,40*KiB);
    auto values=ub.GetWithOffset<bfloat16_t>(16*Columns,48*KiB);
    auto roundedCorr=ub.GetWithOffset<bfloat16_t>(16*Columns,52*KiB),dinput=ub.GetWithOffset<bfloat16_t>(16*Columns,56*KiB);
    auto beta=ub.GetWithOffset<float>(16,60*KiB),rows=ub.GetWithOffset<float>(128,61*KiB);
    auto roundedState=ub.GetWithOffset<bfloat16_t>(64*Columns,64*KiB);
    AscendC::GlobalTensor<bfloat16_t> vg;vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    if(cfg->hasInitial){
        AscendC::GlobalTensor<float> ig;ig.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initial+head*64*KiB));
        AscendC::DataCopyParams copy{64,uint16_t(Columns/8),uint16_t((128-Columns)/8),0};AscendC::DataCopy(hh,ig[lane*8192+band*Columns],copy);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Cast(roundedState,hh,AscendC::RoundMode::CAST_RINT,64*Columns);
    }else AscendC::Duplicate(roundedState,static_cast<bfloat16_t>(0),64*Columns);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(state[lane*64*Columns],roundedState,64*Columns);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(4);
    if constexpr(KDA_NATIVE_WU_CUBE_Y){
        // No per-chunk U/D/Y traffic on AIV. True export closes each state
        // reader before the next reset. With model export=false, all cu
        // initial states are the same zero; two reset tokens may prepost.
        const bool exportState=bool(cfg->exportState);
        for(uint32_t seq=0;seq<sequences;++seq){
            if(exportState){
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(5);
                AscendC::DataCopy(roundedState,state[lane*64*Columns],64*Columns);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::Cast(hh,roundedState,AscendC::RoundMode::CAST_NONE,64*Columns);
                AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final+(uint64_t(seq)*heads+head)*64*KiB));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopyParams cp{64,uint16_t(Columns/8),0,uint16_t((128-Columns)/8)};
                AscendC::DataCopy(fg[lane*8192+band*Columns],hh,cp);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            }
            if(seq+1<sequences){
                AscendC::Duplicate(roundedState,static_cast<bfloat16_t>(0),64*Columns);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopy(state[lane*64*Columns],roundedState,64*Columns);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(4);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();return;
    }
#endif
    for(uint32_t chunk=0;chunk<chunks;++chunk){
        const bool reset=chunk>0 && chunk==endChunk;
        if(reset){++sequence;endChunk=uint32_t(boundaries[sequence+1]/32);}
        const bool sequenceEnd=chunk+1==endChunk;
        const uint32_t slot=chunk%4,epoch=chunk/4+1,owner=((chunk*heads+head)/(20-heads*Bands))&1U;
        GM_ADDR rec=workspace+uint64_t(head)*HeadBytes+slot*WuRecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        // Factors can protect Q/Gamma preparation, but never the W/U reads.
        if constexpr(KDA_NATIVE_WU_EARLY_PROJECT)PcWaitEpoch(PcFactorEpochPtr(flags,2*heads*Bands,slot,2*head*Bands),epoch);
        else PcWaitEpoch(PcSolveEpochPtr(flags,2*heads*Bands,slot,2*head*Bands+owner),epoch);
        if constexpr(KDA_NATIVE_TRACE)wf+=AscendC::GetSystemCycle()-at;
#if defined(__DAV_C220_CUBE__)
        const uint32_t oldH=(80+32*(chunk&1U))*KiB/2,newH=(112-32*(chunk&1U))*KiB/2;
        if(reset){AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(4);LoadProjectState128<Columns>(nz[oldH],state);}
        AscendC::MmadParams mm{};mm.m=32;mm.n=Columns;mm.k=128;mm.cmatrixInitVal=true;
        if constexpr(KDA_NATIVE_WU_EARLY_PROJECT){
            // E and Gamma*H need only the original factor/Gamma publications.
            // H stays in L0B; aa[0] is disjoint from E's aa[8K] and Gamma's
            // aa[32K], so the later W load overwrites no in-flight operand.
            LoadProjectFactor32(nz[8*KiB/2],record[QplusP/2]);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
            BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[oldH]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
            AscendC::Mmad(cc,aa[8*KiB/2],bb,mm);
            PcWaitEpoch(GammaEpoch(workspace,heads,head,slot),epoch);
            AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],record[State/2],diag);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
            BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
            mm.m=128;AscendC::Mmad(cc[64*KiB/4],aa[32*KiB/2],bb,mm);
            // Only ProductsReady, published by producer FIX_S, permits W.
            PcWaitEpoch(PcSolveEpochPtr(flags,2*heads,slot,2*head+owner),epoch);
            LoadProjectFactor32(nz,record[WuWField/2]);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
            BulkLeft<32,128>(aa,nz);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
            mm.m=32;AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
            auto p=AscendC::FixpipeParamsV220(Columns,32,32,Columns,false);p.quantPre=QuantMode_t::NoQuant;
            AscendC::Fixpipe<float,float,ProjectNdOutput>(df,cc[32*KiB/4],p);
            // This flag also proves U is ready to both AIV readers.
            AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(MapCubeFlag(chunk,0));
        }else{
        LoadProjectFactor32(nz,record[WuWField/2]);LoadProjectFactor32(nz[8*KiB/2],record[QplusP/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<32,128>(aa,nz);BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);
        if constexpr(!KDA_NATIVE_WU_CUBE_Y){
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
            auto p=AscendC::FixpipeParamsV220(Columns,32,32,Columns,false);
            if constexpr(KDA_D_BRIDGE_BF16){p.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(dbf,cc[32*KiB/4],p);}
            else {p.quantPre=QuantMode_t::NoQuant;AscendC::Fixpipe<float,float,ProjectNdOutput>(df,cc[32*KiB/4],p);}
            AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(MapCubeFlag(chunk,0));
        }
        AscendC::Mmad(cc,aa[8*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        // Late projection acquired the producer's final ProductsReady, whose
        // owner cannot post W/U input before its Gamma/M/A retirement.
        if constexpr(!KDA_NATIVE_MERGED_READY && !KDA_NATIVE_WU_PRUNE_READY)PcWaitEpoch(GammaEpoch(workspace,heads,head,slot),epoch);
        if constexpr(KDA_NATIVE_TRACE)wg+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_PACKED_GAMMA){
            // Eight 16x16 diagonal NZ fractals; off-diagonal L1 initialized once.
            AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],record[State/2],diag);
        }else LoadProjectState128(nz[48*KiB/2],record[State/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;AscendC::Mmad(cc[64*KiB/4],aa[32*KiB/2],bb,mm);
        }
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        // Both order variants already acquired this same ProductsReady:
        // at loop entry (late) or immediately before the W load (early).
        if constexpr(!KDA_NATIVE_WU_PRUNE_READY)PcWaitEpoch(PcSolveEpochPtr(flags,2*heads*Bands,slot,2*head*Bands+owner),epoch);
        if constexpr(KDA_NATIVE_TRACE)ws+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(!KDA_NATIVE_WU_CUBE_Y)AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapVecFlag(chunk,0));
        if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));wc+=AscendC::GetSystemCycle()-at;}
        LoadProjectFactor32(nz[16*KiB/2],record[KresP/2]);
        if constexpr(KDA_NATIVE_WU_CUBE_Y){
            AscendC::Nd2NzParams u{};u.ndNum=1;u.nValue=32;u.dValue=Columns;u.srcDValue=128;u.dstNzNStride=1;u.dstNzC0Stride=32;
            AscendC::DataCopy(nz[32*KiB/2],record[WuUField/2+band*Columns],u);
        }
        else LoadProjectFactor32<Columns>(nz[40*KiB/2],corr);
        AscendC::Nd2NzParams ma{};ma.ndNum=1;ma.nValue=32;ma.dValue=32;ma.srcDValue=32;ma.dstNzNStride=1;ma.dstNzC0Stride=32;
        AscendC::DataCopy(nz[26*KiB/2],record[MA/2+1024],ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkDeltaLeft(aa[16*KiB/2],nz[16*KiB/2]);BulkLeft<32,32>(aa[26*KiB/2],nz[26*KiB/2]);
        if constexpr(KDA_NATIVE_WU_CUBE_Y)BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        else BulkRight<32,Columns>(bb[40*KiB/2],nz[40*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        // In direct-Y mode, Y-ready proves both AIV U readers retired;
        // Cube-Y has no AIV record readers. All AIC record
        // reads precede this MTE2_S; the remaining recurrence uses only L0/L1.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
        // This AIC is the sole final reader/releaser of the complete record.
        // Corr-ready already joins both AIV readers; a mirrored Free is optional.
        for(uint32_t lane=0;lane<2;lane+=(KDA_NATIVE_SINGLE_FREE?2:1))AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*heads*Bands,slot,2*ordinal+lane),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        mm.k=32;
        if constexpr(KDA_NATIVE_WU_CUBE_Y){
            // C holds Wn*H. Add exact I32*Ub without a D/Y GM bridge.
            mm.m=32;mm.cmatrixInitVal=false;AscendC::Mmad(cc[32*KiB/4],aa[24*KiB/2],bb[32*KiB/2],mm);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
            auto y=AscendC::FixpipeParamsV220(Columns,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2],cc[32*KiB/4],y);
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
            BulkRight<32,Columns>(bb[40*KiB/2],nz[40*KiB/2]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        }
        mm.m=128;mm.cmatrixInitVal=false;AscendC::Mmad(cc[64*KiB/4],aa[16*KiB/2],bb[40*KiB/2],mm);
        mm.m=32;AscendC::Mmad(cc,aa[26*KiB/2],bb[40*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto h=AscendC::FixpipeParamsV220(Columns,128,128,128,false);h.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,AscendC::CFG_NZ>(nz[newH],cc[64*KiB/4],h);
        if(cfg->exportState && sequenceEnd){auto hg=h;hg.dstStride=Columns;AscendC::Fixpipe<bfloat16_t,float,DeltaNdOutput>(state,cc[64*KiB/4],hg);}
        auto o=AscendC::FixpipeParamsV220(Columns,32,32,heads*128,false);o.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(out[(uint64_t(chunk)*32*heads+head)*128+band*Columns],cc,o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));
        if(cfg->exportState && sequenceEnd)AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(5);
#elif defined(__DAV_C220_VEC__)
        if(reset){
            // Model varlen rows have independent zero initial states. Reset
            // is generated inside the FULL launch, after the prior sequence.
            AscendC::Duplicate(roundedState,static_cast<bfloat16_t>(0),64*Columns);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(state[lane*64*Columns],roundedState,64*Columns);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(4);
        }
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapCubeFlag(chunk,0));
        AscendC::GlobalTensor<float> ug;ug.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+WuUField));
        AscendC::DataCopy(work,ug[lane*16*Columns],16*Columns);AscendC::DataCopy(d,df[lane*16*Columns],16*Columns);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Sub(work,work,d,16*Columns);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(roundedCorr,work,AscendC::RoundMode::CAST_RINT,16*Columns);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(corr[lane*16*Columns],roundedCorr,16*Columns);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(MapVecFlag(chunk,0));
        if(cfg->exportState && sequenceEnd){
            AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(5);
            AscendC::DataCopy(roundedState,state[lane*64*Columns],64*Columns);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(hh,roundedState,AscendC::RoundMode::CAST_NONE,64*Columns);
            AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final+(uint64_t(sequence)*heads+head)*64*KiB));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyParams copy{64,uint16_t(Columns/8),0,uint16_t((128-Columns)/8)};AscendC::DataCopy(fg[lane*8192+band*Columns],hh,copy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C220_CUBE__)
    if constexpr(KDA_NATIVE_TRACE){Trace(workspace,heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,heads,1,wf);Trace(workspace,heads,2,wg);Trace(workspace,heads,3,ws);Trace(workspace,heads,4,wc);}
    e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(localRead);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(localWrite);pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);
#elif defined(__DAV_C220_VEC__)
    if constexpr(KDA_NATIVE_TRACE)Trace(workspace,heads,6+lane,AscendC::GetSystemCycle()-begin);
#endif
}
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,
    GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu)
{
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const uint32_t heads=uint32_t(cfg->heads);
    Initialize(workspace,heads);AscendC::SyncAll<false>();
    if(Repair::Group()<20-heads*Bands){
        if(heads==4)Produce<4,20-4*Bands>(q,k,v,g,beta,alog,dt,workspace,uint32_t(cfg->chunks));
        else Produce<8,20-8*Bands>(q,k,v,g,beta,alog,dt,workspace,uint32_t(cfg->chunks));
    }else Consume(v,initial,workspace,output,final,config,cu);
}
}
