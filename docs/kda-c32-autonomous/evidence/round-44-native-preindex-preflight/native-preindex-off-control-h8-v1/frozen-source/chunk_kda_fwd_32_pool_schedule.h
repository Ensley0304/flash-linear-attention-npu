// Private H8 dense bounded producer pool. No public router change.
#pragma once
#include "chunk_kda_fwd_32_pool.h"
#include "chunk_kda_fwd_32_pool_causal_trace.h"
#include "chunk_kda_fwd_32_pool_score_trace.h"
namespace KdaForward::Arch22::Chunk32 {
#if defined(__DAV_C220_VEC__)
template<uint32_t Producers>
__aicore__ inline void PoolPrepareScheduledJob(
    AscendC::TBuf<AscendC::TPosition::VECCALC> &ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> aLog,AscendC::GlobalTensor<float> dtBias,
    GM_ADDR workspace,GM_ADDR flags,uint32_t group,uint32_t lane,uint32_t job,
    float scale,float lower
#if defined(KDA_POOL_CAUSAL_TRACE)
    ,GM_ADDR traceTail,uint32_t total,SupplyTrace *supply
#endif
    )
{
    const uint32_t f=group+Producers*job,head=f%8,chunk=f/8,slot=chunk%PcSlots;
#if defined(KDA_POOL_CAUSAL_TRACE)
    PoolBeginSupply(*supply,traceTail,group,lane,job,total,head,chunk);supply->Mark(6);
#endif
    if(chunk>=PcSlots)for(uint32_t l=0;l<2;++l)
        PcWaitEpoch(PcFreeEpochPtr(flags,16,slot,2*head+l),chunk/PcSlots);
#if defined(KDA_POOL_CAUSAL_TRACE)
    supply->Mark(7);
#endif
    GM_ADDR base=workspace+head*PcHeadBytes;
    AscendC::GlobalTensor<bfloat16_t> prepared;
    AscendC::GlobalTensor<float> metadata;
    prepared.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(base+slot*RecordBytes));
    metadata.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(base+PcSlots*RecordBytes+slot*PcMetadataBytes));
    PcPrepareOwnedFactors(ub,q,k,g,beta,aLog,dtBias,prepared,metadata,flags,16,
        2*head+lane,slot,chunk*Chunk,head,8,job&1U,chunk/PcSlots+1,
        VecReadyFlag(job,0),scale,lower
#if defined(KDA_POOL_CAUSAL_TRACE)
        ,supply
#endif
        );
}
#endif


// Keep C at physical group12+h in BOTH P8 and P12 controls; P8 leaves four
// groups idle after initialization. All20 groups participate in one barrier.
template<uint32_t ProducerCount,uint32_t ReplayMode=0,bool LagOutput=false,
          bool DBf16=true,bool EarlyGamma=true,bool DeltaBf16=true>
__aicore__ inline void RunPreparePoolScheduled(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR aLog,
    GM_ADDR dtBias,GM_ADDR initialState,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR finalState,GM_ADDR tiling,GM_ADDR factorStream)
{
    static_assert(ProducerCount==8 || ProducerCount==12);
    constexpr uint32_t heads=8,aivCount=16;
    constexpr bool quartet=false,Replay=ReplayMode!=0,Output=ReplayMode!=3,SlotPipeline=true;
    constexpr bool FastConsumer=true,BulkCopy=true;
    constexpr uint32_t firstToken=0,valuePart=0,factorEpochBase=0,
        solveEpochBase=0,freeEpochBase=0;
    constexpr bool factorPrefetch=true;
    const auto *td=reinterpret_cast<const __gm__ FusedTilingData *>(tiling);
    if(td->headNum!=heads || td->taskCount!=heads || td->blockNum!=20 || (td->gateFlags&8U)) return;
    const uint32_t chunks=uint32_t(td->seqLen)/Chunk;
#if defined(KDA_POOL_CAUSAL_TRACE)
    GM_ADDR traceTail=factorStream+uint64_t(chunks)*heads*PcReplayBytes;
#endif
#if defined(__DAV_C220_VEC__)
    const uint32_t group=AscendC::GetBlockIdx()/2,lane=AscendC::GetSubBlockIdx();
#else
    const uint32_t group=AscendC::GetBlockIdx();
#endif
    const bool producer=group<ProducerCount,consumer=group>=12;
    const uint32_t role=consumer?1U:0U;
    GM_ADDR flagBase=workspace+heads*PcHeadBytes; // already 128B aligned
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
#if defined(KDA_POOL_CAUSAL_TRACE)
    PoolObservedSlots stages;
#else
    ConsumerL0Slots stages;
#endif
    if(consumer)stages.Init(aa,bb,cc);
    AscendC::GlobalTensor<bfloat16_t> p,ma,corr,state,out;
    AscendC::GlobalTensor<float> score;
    AscendC::GlobalTensor<typename PcBridgeType<DBf16>::Type> d;
    AscendC::GlobalTensor<typename PcBridgeType<DeltaBf16>::Type> delta;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
#elif defined(__DAV_C220_VEC__)
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes);
#if defined(KDA_POOL_CAUSAL_TRACE)
    SupplyTrace producerSupply;
#endif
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
        state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(workspace+head*PcHeadBytes+State));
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
        if constexpr (Replay) return;
        const uint32_t jobs=(heads*chunks+ProducerCount-1-group)/ProducerCount;
        for(uint32_t n=0;n<jobs;++n) {
            const uint32_t f=group+ProducerCount*n,head=f%heads,chunk=f/heads;
            const uint32_t slot=chunk%PcSlots,bank=n&1U;
            const uint32_t flagOrdinal=n;
            GM_ADDR recordBase=workspace+head*PcHeadBytes;
            GM_ADDR rec=recordBase+slot*RecordBytes;
            GM_ADDR immutable=factorStream+(uint64_t(chunk)*heads+head)*PcReplayBytes;
            p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(Replay ? immutable-24*KiB : rec));
            score.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+Score));
#if defined(__DAV_C220_CUBE__)
#if defined(KDA_POOL_CAUSAL_TRACE)
            PoolLocalTrace pt(traceTail,group,0,n,jobs,head,chunk,0);
#endif
            POOL_MARK(1);
            AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(flagOrdinal,0));
            POOL_OBSERVE(MTE2_S,2);POOL_MARK(3);
            const uint32_t pb=bank*PFieldBytes/2;
            LoadScoreFactor32(nz[QscoreL1/2+pb],p[QscoreP/2]);
            LoadScoreFactor32(nz[KscorePlusL1/2+pb],p[KscorePlusP/2]);
            LoadScoreFactor32(nz[KscoreMinusL1/2+pb],p[KscoreMinusP/2]);
            POOL_OBSERVE(MTE2_S,4);
#if defined(KDA_POOL_CAUSAL_TRACE)
            ComputePoolScoreObserved(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],
                nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score,pt);
#else
            ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],
                nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
#endif
            POOL_MARK(11);
            AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(flagOrdinal,0));
            POOL_MARK(12);
#if defined(KDA_POOL_CAUSAL_TRACE)
            pt.Mark(28);pt.Store();
#endif
#elif defined(__DAV_C220_VEC__)
            const bool owner=lane==bank;
            if(n==0) {
                if(owner)PoolPrepareScheduledJob<ProducerCount>(ub,qGm,kGm,gGm,bGm,aGm,dtGm,
                    workspace,flagBase,group,lane,0,scaleBits.value,lowerBits.value
#if defined(KDA_POOL_CAUSAL_TRACE)
                    ,traceTail,jobs,&producerSupply
#endif
                    );
                else AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(0,0));
            }
            // Post the peer's next ordinal token BEFORE any future lease
            // can block. Owner solves current; nonowner prepares next job.
            if(owner && n+1<jobs)AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(n+1,0));
            if(!owner && n+1<jobs)PoolPrepareScheduledJob<ProducerCount>(ub,qGm,kGm,gGm,bGm,aGm,dtGm,
                workspace,flagBase,group,lane,n+1,scaleBits.value,lowerBits.value
#if defined(KDA_POOL_CAUSAL_TRACE)
                    ,traceTail,jobs,&producerSupply
#endif
                    );
#if defined(KDA_POOL_CAUSAL_TRACE)
            if(owner)producerSupply.Mark(31);
#endif
            AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(n,0));
#if defined(KDA_POOL_CAUSAL_TRACE)
            if(owner && producerSupply.active){
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);producerSupply.Mark(1);
            }
#endif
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
                ma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(Replay ? immutable+24*KiB : rec+MA));
#if defined(KDA_POOL_CAUSAL_TRACE)
                producerSupply.Mark(23);
#endif
                AscendC::DataCopy(scores,score,2048);
#if defined(KDA_POOL_CAUSAL_TRACE)
                if(producerSupply.active){AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);producerSupply.Mark(24);}
#endif
                SolveScore32(scores,betas,inverse,lower,coefficients,rowCopy,
                    baseIndex,gatherIndex,gathered,negativeBeta,mOut,aOut);
#if defined(KDA_POOL_CAUSAL_TRACE)
                producerSupply.VectorDone(25);
#endif
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopy(ma,mOut,1024);AscendC::DataCopy(ma[1024],aOut,1024);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#if defined(KDA_POOL_CAUSAL_TRACE)
                producerSupply.Mark(26);
#endif
                AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flagBase,aivCount,slot,2*head+lane),int32_t(chunk/PcSlots+1));
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#if defined(KDA_POOL_CAUSAL_TRACE)
                producerSupply.Mark(27);producerSupply.Store(ub);
#endif
            }
#endif
        }
    } else {
        const uint32_t head=group-12;
        GM_ADDR recordBase=workspace+head*PcHeadBytes;
        GM_ADDR metadataBase=recordBase+PcSlots*RecordBytes;
#if defined(__DAV_C220_CUBE__)
        stages.BeginTask();
#endif
        for(uint32_t chunk=0;chunk<chunks;++chunk) {
            const uint32_t slot=chunk%PcSlots,bank=chunk&1U,flagOrdinal=chunk;
            GM_ADDR rec=recordBase+slot*RecordBytes;
            GM_ADDR immutable=factorStream+(uint64_t(chunk)*heads+head)*PcReplayBytes;
            p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(Replay ? immutable-24*KiB : rec));
            ma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(Replay ? immutable+24*KiB : rec+MA));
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
            metadata.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(Replay ? immutable+28*KiB : metadataBase+slot*PcMetadataBytes));
#endif
#if defined(KDA_POOL_CAUSAL_TRACE)
            PoolLocalTrace pt(traceTail,group,
#if defined(__DAV_C220_CUBE__)
                0,
#else
                1+lane,
#endif
                chunk,chunks,head,chunk,1);
#if defined(__DAV_C220_CUBE__)
            stages.BeginTrace(pt);
#endif
#endif
            // Same consumer operation sequence and BF16 boundaries as85147d98.
            // Only cross-group epoch addressing uses logical head/lane.
#include "chunk_kda_fwd_32_pool_scheduled_consumer.inc"
#if defined(KDA_POOL_CAUSAL_TRACE)
            pt.Mark(28);pt.Store();
#endif
        }
#if defined(__DAV_C220_CUBE__)
        stages.EndTask();stages.Release();
#endif
    }
}
} // namespace KdaForward::Arch22::Chunk32
