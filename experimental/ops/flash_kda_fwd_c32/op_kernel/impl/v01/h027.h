// Private H8 dense bounded producer pool. No public router change.
#pragma once
#include "h015.h"
#include "h026.h"
#ifndef FLC32V01_KDA_WU_AIC_READY
#define FLC32V01_KDA_WU_AIC_READY false
#endif
#ifndef FLC32V01_KDA_WU_BETA_BATCH
#define FLC32V01_KDA_WU_BETA_BATCH false
#endif
namespace FLC32V01_KdaForward::FLC32V01_Arch22::FLC32V01_Chunk32 {
constexpr uint32_t WuWField=180*KiB,WuUField=188*KiB,WuRecordBytes=204*KiB;
constexpr uint32_t WuHeadBytes=PcSlots*(WuRecordBytes+PcMetadataBytes);
// Future score tokens may be posted before current beta operands exist.
// Give W/U its own counters so those future tokens cannot satisfy this join.
__aicore__ inline uint32_t WuPoolInputFlag(uint32_t n) {return 6U+((n/15)&1U);}
__aicore__ inline uint32_t WuPoolResultFlag(uint32_t n) {return 8U+((n/15)&1U);}
#if defined(__DAV_C220_VEC__)
template<uint32_t Producers>
__aicore__ inline void WuPoolPrepareJob(
    AscendC::TBuf<AscendC::TPosition::VECCALC> &ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> aLog,AscendC::GlobalTensor<float> dtBias,
    GM_ADDR workspace,GM_ADDR flags,uint32_t group,uint32_t lane,uint32_t job,
    float scale,float lower)
{
    const uint32_t f=group+Producers*job,head=f%8,chunk=f/8,slot=chunk%PcSlots;
    if(chunk>=PcSlots)for(uint32_t l=0;l<2;++l)
        PcWaitEpoch(PcFreeEpochPtr(flags,16,slot,2*head+l),chunk/PcSlots);
    GM_ADDR base=workspace+head*WuHeadBytes;
    AscendC::GlobalTensor<bfloat16_t> prepared;
    AscendC::GlobalTensor<float> metadata;
    prepared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(base+slot*WuRecordBytes));
    metadata.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(base+PcSlots*WuRecordBytes+slot*PcMetadataBytes));
    PcPrepareOwnedFactors(ub,q,k,g,beta,aLog,dtBias,prepared,metadata,flags,16,
        2*head+lane,slot,chunk*Chunk,head,8,job&1U,chunk/PcSlots+1,
        VecReadyFlag(job,0),scale,lower);
}
#endif

#if defined(__DAV_C220_VEC__)
__aicore__ inline void WuPoolBetaOperands(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> v,AscendC::GlobalTensor<bfloat16_t> record,
    AscendC::LocalTensor<float> beta,uint32_t token,uint32_t head,uint32_t heads)
{
    constexpr uint32_t W=WorkUb;
    if constexpr(FLC32V01_KDA_WU_BETA_BATCH) {
        // One 32-row transfer per operand, same FP32 element products and
        // BF16 rounding as two WuBeta16 calls. Scratch is dead after S2.
        auto raw32=ub.GetWithOffset<bfloat16_t>(4096,W);
        auto work32=ub.GetWithOffset<float>(4096,W+8*KiB);
        auto rows32=ub.GetWithOffset<float>(256,W+24*KiB);
        auto result32=ub.GetWithOffset<bfloat16_t>(4096,W+26*KiB);
        for(uint32_t operand=0;operand<2;++operand) {
            if(operand==0)AscendC::DataCopy(raw32,record[KplusP/2],4096);
            else {
                AscendC::DataCopyParams inputRows{32,8,static_cast<uint16_t>((heads-1)*8),0};
                AscendC::DataCopy(raw32,v[(uint64_t(token)*heads+head)*128],inputRows);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(work32,raw32,AscendC::RoundMode::CAST_NONE,4096);
            AscendC::Brcb(rows32,beta,4,{1,8});AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(work32,work32,rows32,64,32,{1,1,0,16,16,1});
            AscendC::Mul(work32[64],work32[64],rows32,64,32,{1,1,0,16,16,1});
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(result32,work32,AscendC::RoundMode::CAST_RINT,4096);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(record[(operand==0?D:Ccorr)/2],result32,4096);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        return;
    }
    auto raw=ub.GetWithOffset<bfloat16_t>(2048,W);
    auto work=ub.GetWithOffset<float>(2048,W+4*KiB);
    auto rows=ub.GetWithOffset<float>(128,W+12*KiB);
    auto result=ub.GetWithOffset<bfloat16_t>(2048,W+16*KiB);
    for(uint32_t half=0;half<2;++half) {
        AscendC::DataCopy(raw,record[KplusP/2+half*2048],2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        WuBeta16(raw,beta[half*16],work,rows,result);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[D/2+half*2048],result,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::DataCopyParams inputRows{16,8,static_cast<uint16_t>((heads-1)*8),0};
        AscendC::DataCopy(raw,v[(uint64_t(token+half*16)*heads+head)*128],inputRows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        WuBeta16(raw,beta[half*16],work,rows,result);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[Ccorr/2+half*2048],result,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}
#endif

// Keep C at physical group12+h in BOTH P8 and P12 controls; P8 leaves four
// groups idle after initialization. All20 groups participate in one barrier.
template<uint32_t ProducerCount,bool DBf16=false,bool EarlyGamma=true,bool DeltaBf16=true>
__aicore__ inline void RunWuPool(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR aLog,
    GM_ADDR dtBias,GM_ADDR initialState,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR finalState,GM_ADDR tiling)
{
    static_assert(ProducerCount==8 || ProducerCount==12);
    constexpr uint32_t heads=8,aivCount=16;
    constexpr bool quartet=false,Replay=false,Output=true,SlotPipeline=true;
    constexpr bool FastConsumer=true,BulkCopy=true,LagOutput=false;
    constexpr uint32_t firstToken=0,valuePart=0,factorEpochBase=0,
        solveEpochBase=0,freeEpochBase=0;
    constexpr bool factorPrefetch=true;
    const auto *td=reinterpret_cast<const __gm__ FusedTilingData *>(tiling);
    if(td->headNum!=heads || td->taskCount!=heads || td->blockNum!=20 || (td->gateFlags&8U)) return;
    const uint32_t chunks=uint32_t(td->seqLen)/Chunk;
#if defined(__DAV_C220_VEC__)
    const uint32_t group=AscendC::GetBlockIdx()/2,lane=AscendC::GetSubBlockIdx();
#else
    const uint32_t group=AscendC::GetBlockIdx();
#endif
    const bool producer=group<ProducerCount,consumer=group>=12;
    const uint32_t role=consumer?1U:0U;
    GM_ADDR flagBase=workspace+heads*WuHeadBytes; // already 128B aligned
    AscendC::TPipe pipe;
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,SlotsL0ABytes);
    pipe.InitBuffer(l0b,SlotsL0BBytes);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>();auto aa=l0a.Get<bfloat16_t>();
    auto bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    AscendC::TEventID wuPublish{};
    if constexpr(FLC32V01_KDA_WU_AIC_READY) {if(producer)wuPublish=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();}
    ConsumerL0Slots stages;if(consumer)stages.Init(aa,bb,cc);
    AscendC::GlobalTensor<bfloat16_t> p,ma,corr,state,out;
    AscendC::GlobalTensor<float> score;
    AscendC::GlobalTensor<typename PcBridgeType<DBf16>::Type> d;
    AscendC::GlobalTensor<typename PcBridgeType<DeltaBf16>::Type> delta;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
#elif defined(__DAV_C220_VEC__)
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes);
    AscendC::GlobalTensor<bfloat16_t> qGm,kGm,vGm,p,ma,corr,state;
    AscendC::GlobalTensor<float> gGm,bGm,aGm,dtGm,score,metadata,initialGm,finalGm;
    AscendC::GlobalTensor<typename PcBridgeType<DBf16>::Type> d;
    AscendC::GlobalTensor<typename PcBridgeType<DeltaBf16>::Type> delta;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k));
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v));
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(g));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta));
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLog));
    dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dtBias));
    union{uint32_t bits;float value;}scaleBits,lowerBits;
    scaleBits.bits=uint32_t(td->scaleBf16)<<16;lowerBits.bits=uint32_t(td->gateScaleBits);
    if(consumer) {
        const uint32_t head=group-12,index=head*2+lane;
        for(uint32_t slot=0;slot<PcSlots;++slot) {
            AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flagBase,aivCount,slot,index),0);
            AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flagBase,aivCount,slot,index),0);
            AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flagBase,aivCount,slot,index),0);
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        initialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(initialState+head*KeyDim*ValueDim*4));
        finalGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(finalState+head*KeyDim*ValueDim*4));
        state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(workspace+head*WuHeadBytes+State));
        auto oldState=ub.GetWithOffset<bfloat16_t>(8192,StateUb);
        auto initialLocal=ub.GetWithOffset<float>(8192,WorkUb);
        if(td->hasInitialState) {
            AscendC::DataCopy(initialLocal,initialGm[lane*8192],8192);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(oldState,initialLocal,AscendC::RoundMode::CAST_RINT,8192);
        } else AscendC::Duplicate(oldState,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(state[lane*8192],oldState,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
    AscendC::SyncAll<false>(); // one launch-wide initialization; no per-job collective
    if(!producer && !consumer)return;
    if(producer) {
        const uint32_t jobs=(heads*chunks+ProducerCount-1-group)/ProducerCount;
        for(uint32_t n=0;n<jobs;++n) {
            const uint32_t f=group+ProducerCount*n,head=f%heads,chunk=f/heads;
            const uint32_t slot=chunk%PcSlots,bank=n&1U;
            const uint32_t flagOrdinal=n;
            GM_ADDR recordBase=workspace+head*WuHeadBytes;
            GM_ADDR rec=recordBase+slot*WuRecordBytes;
            p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec));
            score.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+Score));
#if defined(__DAV_C220_CUBE__)
            AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(flagOrdinal,0));
            const uint32_t pb=bank*PFieldBytes/2;
            LoadScoreFactor32(nz[QscoreL1/2+pb],p[QscoreP/2]);
            LoadScoreFactor32(nz[KscorePlusL1/2+pb],p[KscorePlusP/2]);
            LoadScoreFactor32(nz[KscoreMinusL1/2+pb],p[KscoreMinusP/2]);
            ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],
                nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
            AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(flagOrdinal,0));
            AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(WuPoolInputFlag(flagOrdinal));
            const uint32_t mb=bank*KiB;
            AscendC::GlobalTensor<bfloat16_t> betaInput,wuW;
            betaInput.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
            wuW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec+WuWField));
            AscendC::GlobalTensor<float> wuU,dummy;
            wuU.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+WuUField));
            dummy.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+D));
            AscendC::Nd2NzParams small{};small.ndNum=1;small.nValue=32;small.dValue=32;
            small.srcDValue=32;small.dstNzNStride=1;small.dstNzC0Stride=32;
            AscendC::DataCopy(nz[ML1/2+mb],betaInput[MA/2],small);
            LoadProjectFactor32(nz[KplusL1/2+pb],betaInput[D/2]);
            LoadProjectFactor32(nz[CcorrL1/2+pb],betaInput[Ccorr/2]);
            WuProduct32<false>(nz[ML1/2+mb],nz[KplusL1/2+pb],aa,bb,cc[Short1L0C/4],dummy,wuW,true);
            WuProduct32(nz[ML1/2+mb],nz[CcorrL1/2+pb],aa,bb,cc[Short1L0C/4],wuU,wuW,false);
            if constexpr(FLC32V01_KDA_WU_AIC_READY) {
                // Publish only after a true FIX->Scalar retirement. The AIV
                // has released its beta scratch and can prepare future work.
                AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(wuPublish));
                AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(wuPublish));
                AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flagBase,aivCount,slot,2*head+bank),int32_t(chunk/PcSlots+1));
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            } else AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(WuPoolResultFlag(flagOrdinal));
#elif defined(__DAV_C220_VEC__)
            const bool owner=lane==bank;
            if(n==0) {
                if(owner)WuPoolPrepareJob<ProducerCount>(ub,qGm,kGm,gGm,bGm,aGm,dtGm,
                    workspace,flagBase,group,lane,0,scaleBits.value,lowerBits.value);
                else AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(0,0));
            }
            // Post the peer's next ordinal token BEFORE any future lease
            // can block. Owner solves current; nonowner prepares next job.
            // A future lease may block: publish the nonowner's current W/U
            // token first, so the owner can finish current W/U and release
            // consumers independently of that future preparation.
            if(!owner)AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(WuPoolInputFlag(flagOrdinal));
            if(owner && n+1<jobs)AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(n+1,0));
            if(!owner && n+1<jobs)WuPoolPrepareJob<ProducerCount>(ub,qGm,kGm,gGm,bGm,aGm,dtGm,
                workspace,flagBase,group,lane,n+1,scaleBits.value,lowerBits.value);
            AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(n,0));
            if(owner) {
                constexpr uint32_t W=WorkUb;
                auto betas=ub.GetWithOffset<float>(Chunk,MetadataUb+bank*2*KiB);
                auto scores=ub.GetWithOffset<float>(2048,W);
                auto inverse=ub.GetWithOffset<float>(1024,W+8*KiB);
                auto lower=ub.GetWithOffset<float>(1024,W+12*KiB);
                auto negativeBeta=ub.GetWithOffset<float>(32,W+16*KiB);
                auto rowCopy=ub.GetWithOffset<float>(32,W+16*KiB+128);
                auto baseIndex=ub.GetWithOffset<int32_t>(32,W+16*KiB+256);
                auto gatherIndex=ub.GetWithOffset<int32_t>(Chunk*Chunk,W+20*KiB);
                auto gathered=ub.GetWithOffset<float>(Chunk*Chunk,W+24*KiB);
                auto coefficients=ub.GetWithOffset<float>((Chunk-1)*Chunk*8,W+28*KiB);
                auto mOut=ub.GetWithOffset<bfloat16_t>(1024,W+60*KiB);
                auto aOut=ub.GetWithOffset<bfloat16_t>(1024,W+62*KiB);
                ma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec+MA));
                AscendC::DataCopy(scores,score,2048);
                SolveScore32(scores,betas,inverse,lower,coefficients,rowCopy,
                    baseIndex,gatherIndex,gathered,negativeBeta,mOut,aOut);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopy(ma,mOut,1024);AscendC::DataCopy(ma[1024],aOut,1024);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                WuPoolBetaOperands(ub,vGm,p,betas,chunk*Chunk,head,heads);
            }
            if(owner)AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(WuPoolInputFlag(flagOrdinal));
            if constexpr(!FLC32V01_KDA_WU_AIC_READY) {
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(WuPoolResultFlag(flagOrdinal));
                if(owner) {
                    AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flagBase,aivCount,slot,2*head+lane),int32_t(chunk/PcSlots+1));
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                }
            }
#endif
        }
    } else {
        const uint32_t head=group-12;
        GM_ADDR recordBase=workspace+head*WuHeadBytes;
        GM_ADDR metadataBase=recordBase+PcSlots*WuRecordBytes;
#if defined(__DAV_C220_CUBE__)
        stages.BeginTask();
#endif
        for(uint32_t chunk=0;chunk<chunks;++chunk) {
            const uint32_t slot=chunk%PcSlots,bank=chunk&1U,flagOrdinal=chunk;
            GM_ADDR rec=recordBase+slot*WuRecordBytes;
            p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec));
            ma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec+MA));
            corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec+Ccorr));
            state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec+State));
            d.SetGlobalBuffer(reinterpret_cast<__gm__ typename PcBridgeType<DBf16>::Type *>(rec+D));
            delta.SetGlobalBuffer(reinterpret_cast<__gm__ typename PcBridgeType<DeltaBf16>::Type *>(rec+Delta));
#if defined(__DAV_C220_CUBE__)
            const uint32_t pb=bank*PFieldBytes/2,mb=bank*KiB,cb=bank*4*KiB,
                sb=bank*16*KiB,eb=bank*4*KiB;
#elif defined(__DAV_C220_VEC__)
            const uint32_t index=2*head+lane,peer=index;
            const uint32_t solveOwnerLane=((head+heads*chunk)/ProducerCount)&1U;
            metadata.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(metadataBase+slot*PcMetadataBytes));
#endif
            // Same consumer operation sequence and BF16 boundaries as85147d98.
            // Only cross-group epoch addressing uses logical head/lane.
#include "h028.h"
        }
#if defined(__DAV_C220_CUBE__)
        stages.EndTask();stages.Release();
#endif
    }
#if defined(__DAV_C220_CUBE__)
    if constexpr(FLC32V01_KDA_WU_AIC_READY) {if(producer)pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(wuPublish);}
#endif
}
} // namespace FLC32V01_KdaForward::FLC32V01_Arch22::FLC32V01_Chunk32
