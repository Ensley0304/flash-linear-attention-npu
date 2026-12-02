// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
// Experimental fixed producer/consumer MIX pair per head. The production
// single-group RunFixed remains the default until all eight gates pass.
#include "chunk_kda_fwd_32.h"

namespace KdaForward::Arch22::Chunk32 {
constexpr uint32_t PcSlots=4;
constexpr uint32_t PcMetadataBytes=KiB;
constexpr uint32_t PcHeadBytes=PcSlots*(RecordBytes+PcMetadataBytes);

__aicore__ inline void RunProducerConsumer(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR aLog,
    GM_ADDR dtBias,GM_ADDR initialState,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR finalState,GM_ADDR tiling)
{
    const __gm__ FusedTilingData *td=
        reinterpret_cast<const __gm__ FusedTilingData *>(tiling);
    const uint32_t heads=static_cast<uint32_t>(td->headNum);
    const uint32_t sequences=static_cast<uint32_t>(td->taskCount)/heads;
    const bool balancedVarlen=(td->gateFlags&8U)!=0;
    const uint32_t pairCount=static_cast<uint32_t>(td->blockNum)/2;
#if defined(__DAV_C220_VEC__)
    const uint32_t index=AscendC::GetBlockIdx();
    const uint32_t group=index/2;
    const uint32_t lane=AscendC::GetSubBlockIdx();
#else
    const uint32_t group=AscendC::GetBlockIdx();
#endif
    const uint32_t pair=group/2,role=group&1;
    GM_ADDR recordBase=workspace+pair*PcHeadBytes;
    GM_ADDR metadataBase=recordBase+PcSlots*RecordBytes;
    GM_ADDR flagBase=workspace+pairCount*PcHeadBytes;
    AscendC::TPipe pipe;
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);
    pipe.InitBuffer(l0a,8*KiB);
    pipe.InitBuffer(l0b,32*KiB);
    pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>();
    auto aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();
    auto cc=l0c.Get<float>();
    AscendC::GlobalTensor<bfloat16_t> p,ma,corr,state,out;
    AscendC::GlobalTensor<float> score,d,delta;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
#elif defined(__DAV_C220_VEC__)
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub,UbBytes);
    AscendC::GlobalTensor<bfloat16_t> qGm,kGm,vGm,p,ma,corr,state;
    AscendC::GlobalTensor<float> gGm,bGm,aGm,dtGm,initialGm,score,d,delta,finalGm,metadata;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k));
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v));
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(g));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta));
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLog));
    dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dtBias));
    union {uint32_t bits;float value;} scaleBits,lowerBits;
    scaleBits.bits=static_cast<uint32_t>(td->scaleBf16)<<16;
    lowerBits.bits=static_cast<uint32_t>(td->gateScaleBits);
    auto syncUb=ub.GetWithOffset<int32_t>(8,WorkUb+104*KiB);
    auto zero=ub.GetWithOffset<int32_t>(8,WorkUb+104*KiB+32);
#endif
    // Three-segment candidate: assign independent (sequence,head) tasks to
    // resident pairs. H4 uses eight pairs; H8 uses ten pairs (20 AIC total).
    const uint32_t pairTasks=balancedVarlen
        ? (heads==4 ? (pair<4 ? 1U : 2U) : (pair<8 ? 2U : 4U))
        : sequences;
#if defined(__DAV_C220_VEC__)
    const uint32_t aivCount=static_cast<uint32_t>(td->blockNum)*2;
    AscendC::GlobalTensor<int32_t> syncFlags,doneFlags;
    syncFlags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(flagBase));
    doneFlags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
        flagBase+3*PcSlots*aivCount*32));
    if(balancedVarlen) {
        AscendC::Duplicate(zero,0,8);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        for(uint32_t flagSlot=0;flagSlot<3*PcSlots;++flagSlot)
            AscendC::DataCopy(syncFlags[(flagSlot*aivCount+index)*8],zero,8);
        AscendC::DataCopy(doneFlags[index*8],zero,8);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
    if(balancedVarlen)
        AscendC::SyncAll<false>();
    uint32_t flagChunkBase=0;
    for(uint32_t step=0;step<pairTasks;++step) {
        uint32_t seq=step,head=pair;
        if(balancedVarlen) {
            if(heads==4) {
                head=pair<4 ? pair : pair-4;
                seq=pair<4 ? 2U : step;
            } else if(pair<4) {
                head=pair;seq=step==0 ? 2U : 1U;
            } else if(pair<8) {
                head=pair;seq=step==0 ? 2U : 0U;
            } else {
                const uint32_t base=pair==8 ? 0U : 2U;
                head=step<2 ? 4U+base+step : base+step-2;
                seq=step<2 ? 1U : 0U;
            }
        }
        const uint32_t firstToken=static_cast<uint32_t>(td->cuData[seq]);
        const uint32_t endToken=static_cast<uint32_t>(td->cuData[seq+1]);
        const uint32_t chunks=(endToken-firstToken)/Chunk;
#if defined(__DAV_C220_VEC__)
        // Each ring slot owns factor/metadata READY, M/A READY, and FREE
        // 32 B target flags per AIV.
        // The 4-slot queue can actually lead by four generations only when
        // distinct ready flags can hold four unconsumed notifications.
        if(!balancedVarlen) {
            AscendC::Duplicate(zero,0,8);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            for(uint32_t flagSlot=0;flagSlot<3*PcSlots;++flagSlot)
                AscendC::DataCopy(syncFlags[(flagSlot*aivCount+index)*8],zero,8);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        } else if(role==0 && step>0) {
            // The consumer's final S7 has released the pair's record ring.
            AscendC::IBWait<false>(doneFlags,syncUb,index,0);
        }
#endif
        if(!balancedVarlen)
            AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        if(role==1) {
            const uint32_t task=seq*heads+head;
            initialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                initialState+task*KeyDim*ValueDim*sizeof(float)));
            finalGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                finalState+task*KeyDim*ValueDim*sizeof(float)));
            state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                recordBase+State));
            auto oldState=ub.GetWithOffset<bfloat16_t>(8192,StateUb);
            auto initialLocal=ub.GetWithOffset<float>(8192,WorkUb);
            if(td->hasInitialState) {
                AscendC::DataCopy(initialLocal,initialGm[lane*8192],8192);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::Cast(oldState,initialLocal,AscendC::RoundMode::CAST_RINT,8192);
            } else {
                AscendC::Duplicate(oldState,static_cast<bfloat16_t>(0),8192);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(state[lane*8192],oldState,8192);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
#endif
        for(uint32_t chunk=0;chunk<chunks;++chunk) {
            const uint32_t slot=chunk%PcSlots,bank=chunk&1;
            // Without a whole-grid barrier between independent pair tasks,
            // keep CrossCore flag generations monotonic across their chunks.
            const uint32_t flagOrdinal=balancedVarlen ? flagChunkBase+chunk : chunk;
            GM_ADDR rec=recordBase+slot*RecordBytes;
#if defined(__DAV_C220_CUBE__)
            p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec));
            ma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec+MA));
            corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec+Ccorr));
            score.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+Score));
            d.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+D));
            delta.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+Delta));
            uint32_t pb=bank*(PFieldBytes/2),mb=bank*KiB,
                     cb=bank*(8*KiB/2),sb=bank*(32*KiB/2),eb=bank*(16*KiB/4);
            if(role==0) {
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(flagOrdinal,0));
                LoadScoreFactor32(nz[QscoreL1/2+pb],p[QscoreP/2]);
                LoadScoreFactor32(nz[KscorePlusL1/2+pb],p[KscorePlusP/2]);
                LoadScoreFactor32(nz[KscoreMinusL1/2+pb],p[KscoreMinusP/2]);
                ComputeScoreTriangular32(
                    nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],
                    nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
                AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(flagOrdinal,0));
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(flagOrdinal,1));
            } else {
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(flagOrdinal,0));
                GM_ADDR previous=recordBase+
                    (chunk==0 ? slot : (chunk-1)%PcSlots)*RecordBytes+State;
                state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(previous));
                LoadProjectFactor32(nz[QplusL1/2+pb],p[QplusP/2]);
                LoadProjectFactor32(nz[KplusL1/2+pb],p[KplusP/2]);
                LoadProjectFactor32(nz[KresL1/2+pb],p[KresP/2]);
                LoadProjectState128(nz[StateL1/2+sb],state);
                ProjectState32<false>(nz[KplusL1/2+pb],nz[StateL1/2+sb],
                                      aa,bb,cc[Short0L0C/4],d);
                AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(flagOrdinal,1));
                ProjectState32<true>(nz[QplusL1/2+pb],nz[StateL1/2+sb],
                                     aa,bb,cc[E0L0C/4+eb],d);
                // The producer's solve runs concurrently with S3/S8a/S4;
                // only the M/A load and its later consumers wait for it.
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(flagOrdinal,1));
                AscendC::Nd2NzParams small{};
                small.ndNum=1;small.nValue=Chunk;small.dValue=Chunk;
                small.srcDValue=Chunk;small.dstNzNStride=1;
                small.dstNzC0Stride=Chunk;
                AscendC::DataCopy(nz[ML1/2+mb],ma,small);
                AscendC::DataCopy(nz[AL1/2+mb],ma[Chunk*Chunk],small);
                LoadProjectFactor32(nz[CcorrL1/2+cb],corr);
                ComputeY32(nz[ML1/2+mb],nz[CcorrL1/2+cb],nz[YL1/2+cb],
                           aa,bb,cc[Short0L0C/4]);
                ComputeDelta32(nz[KresL1/2+pb],nz[YL1/2+cb],aa,bb,
                               cc[DeltaL0C/4],delta);
                AccumulateOutput32(nz[AL1/2+mb],nz[YL1/2+cb],aa,bb,
                    cc[E0L0C/4+eb],
                    out[((firstToken+chunk*Chunk)*heads+head)*ValueDim],
                    heads*ValueDim);
                AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(flagOrdinal,2));
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(StateReadyFlag(flagOrdinal));
            }
#elif defined(__DAV_C220_VEC__)
            p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec));
            ma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec+MA));
            corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec+Ccorr));
            state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec+State));
            score.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+Score));
            d.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+D));
            delta.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+Delta));
            metadata.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                metadataBase+slot*PcMetadataBytes));
            const uint32_t peer=index+(role==0 ? 2 : -int32_t(2));
            AscendC::GlobalTensor<int32_t> factorFlags,solveFlags,freeFlags;
            factorFlags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                flagBase+slot*aivCount*32));
            solveFlags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                flagBase+(PcSlots+slot)*aivCount*32));
            freeFlags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                flagBase+(2*PcSlots+slot)*aivCount*32));
            if(role==0) {
                // The owner of chunk j prefetched its own 16 rows while it
                // was the non-owner of j-1. It also consumed this slot's
                // FREE credit then; do not consume that IB flag twice.
                const bool prefetched=chunk>0 && lane==bank;
                if(!prefetched) {
                    if(chunk>=PcSlots)
                        AscendC::IBWait<false>(freeFlags,syncUb,index,0);
                    if(chunk==0)
                        PrepareFactors32<false,true>(ub,qGm,kGm,gGm,bGm,aGm,dtGm,p,
                            firstToken,head,heads,lane,bank,
                            scaleBits.value,lowerBits.value,VecReadyFlag(flagOrdinal,0));
                    else
                        PrepareFactors32<true,true>(ub,qGm,kGm,gGm,bGm,aGm,dtGm,p,
                            firstToken+chunk*Chunk,head,heads,lane,bank,
                            scaleBits.value,lowerBits.value,VecReadyFlag(flagOrdinal,0));
                }
                auto betas=ub.GetWithOffset<float>(Chunk,MetadataUb+bank*2*KiB);
                auto gamma=ub.GetWithOffset<float>(KeyDim,MetadataUb+bank*2*KiB+128);
                if(!prefetched) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::DataCopy(metadata[lane*16],betas[lane*16],16);
                    AscendC::DataCopy(metadata[32+lane*64],gamma[lane*64],64);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::IBSet<false>(factorFlags,syncUb,peer,0);
                }
                // The next gate prefix is independent of the current score
                // and solve. Use the other metadata bank while S1 runs.
                if(chunk+1<chunks)
                    PrepareGatePrefix32(ub,gGm,bGm,aGm,dtGm,
                        firstToken+(chunk+1)*Chunk,head,heads,
                        bank^1,lowerBits.value);
                const bool prefetchNext=lane!=bank && chunk+1<chunks;
                if(prefetchNext) {
                    const uint32_t nextSlot=(chunk+1)%PcSlots;
                    const uint32_t nextBank=bank^1;
                    AscendC::GlobalTensor<int32_t> nextFactorFlags,nextFreeFlags;
                    nextFactorFlags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                        flagBase+nextSlot*aivCount*32));
                    nextFreeFlags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                        flagBase+(2*PcSlots+nextSlot)*aivCount*32));
                    if(chunk+1>=PcSlots)
                        AscendC::IBWait<false>(nextFreeFlags,syncUb,index,0);
                    GM_ADDR nextRec=recordBase+nextSlot*RecordBytes;
                    p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(nextRec));
                    metadata.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                        metadataBase+nextSlot*PcMetadataBytes));
                    // Preserve the original score/projection arithmetic, but
                    // defer its CrossCore flag until VecReady1(j) is set.
                    // Both handshakes may map to the same hardware flag.
                    const uint32_t nextOrdinal=balancedVarlen
                        ? flagChunkBase+chunk+1 : chunk+1;
                    PrepareFactors32<true,true,false>(ub,qGm,kGm,gGm,bGm,aGm,dtGm,p,
                        firstToken+(chunk+1)*Chunk,head,heads,lane,nextBank,
                        scaleBits.value,lowerBits.value,VecReadyFlag(nextOrdinal,0));
                    auto nextBetas=ub.GetWithOffset<float>(Chunk,
                        MetadataUb+nextBank*2*KiB);
                    auto nextGamma=ub.GetWithOffset<float>(KeyDim,
                        MetadataUb+nextBank*2*KiB+128);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::DataCopy(metadata[lane*16],nextBetas[lane*16],16);
                    AscendC::DataCopy(metadata[32+lane*64],nextGamma[lane*64],64);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::IBSet<false>(nextFactorFlags,syncUb,peer,0);
                }
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(flagOrdinal,0));
                if(lane==bank) {
                    constexpr uint32_t W=WorkUb;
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
                    AscendC::DataCopy(scores,score,2048);
                    SolveScore32(scores,betas,inverse,lower,coefficients,rowCopy,
                        baseIndex,gatherIndex,gathered,negativeBeta,mOut,aOut);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::DataCopy(ma,mOut,1024);
                    AscendC::DataCopy(ma[1024],aOut,1024);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::IBSet<false>(solveFlags,syncUb,peer,0);
                }
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(flagOrdinal,1));
                if(prefetchNext) {
                    const uint32_t nextOrdinal=balancedVarlen
                        ? flagChunkBase+chunk+1 : chunk+1;
                    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(nextOrdinal,0));
                }
            } else {
                AscendC::IBWait<false>(factorFlags,syncUb,index,0);
                auto betas=ub.GetWithOffset<float>(Chunk,MetadataUb+bank*2*KiB);
                auto gamma=ub.GetWithOffset<float>(KeyDim,MetadataUb+bank*2*KiB+128);
                AscendC::DataCopy(betas[lane*16],metadata[lane*16],16);
                AscendC::DataCopy(gamma[lane*64],metadata[32+lane*64],64);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(flagOrdinal,0));
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(flagOrdinal,1));
                constexpr uint32_t W=WorkUb;
                auto values=ub.GetWithOffset<bfloat16_t>(2048,VUb);
                auto dLocal=ub.GetWithOffset<float>(2048,W);
                auto work4=ub.GetWithOffset<float>(2048,W+8*KiB);
                auto cOut=ub.GetWithOffset<bfloat16_t>(2048,W+16*KiB);
                AscendC::DataCopy(dLocal,d[lane*2048],2048);
                for(uint32_t row=0;row<16;++row) {
                    uint64_t source=(uint64_t(firstToken+chunk*Chunk+lane*16+row)*heads+head)*ValueDim;
                    AscendC::DataCopy(values[row*ValueDim],vGm[source],ValueDim);
                }
                CorrectValues16(values,dLocal,betas[lane*16],work4,cOut);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopy(corr[lane*2048],cOut,2048);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                if(lane==bank)
                    AscendC::IBWait<false>(solveFlags,syncUb,index,0);
                // Ccorr and M/A are both ready. Preserve the local flag
                // counter order: VecReady0 then VecReady1 on both lanes.
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(flagOrdinal,1));
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(flagOrdinal,2));
                auto currentState=ub.GetWithOffset<bfloat16_t>(8192,StateUb+bank*16*KiB);
                auto nextState=ub.GetWithOffset<bfloat16_t>(8192,StateUb+(bank^1)*16*KiB);
                auto d64=ub.GetWithOffset<float>(8192,W);
                auto work7=ub.GetWithOffset<float>(8192,W+32*KiB);
                auto rowScale7=ub.GetWithOffset<float>(512,W+64*KiB);
                AscendC::DataCopy(d64,delta[lane*8192],8192);
                UpdateState64(currentState,d64,gamma[lane*64],work7,rowScale7,nextState);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopy(state[lane*8192],nextState,8192);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                if(td->outputFinalState && chunk+1==chunks) {
                    AscendC::Cast(work7,nextState,AscendC::RoundMode::CAST_NONE,8192);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::DataCopy(finalGm[lane*8192],work7,8192);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                }
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(StateReadyFlag(flagOrdinal));
                if(chunk>=1 && chunk-1+PcSlots<chunks) {
                    AscendC::GlobalTensor<int32_t> previousFree;
                    const uint32_t previousSlot=(chunk-1)%PcSlots;
                    previousFree.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                        flagBase+(2*PcSlots+previousSlot)*aivCount*32));
                    AscendC::IBSet<false>(previousFree,syncUb,peer,0);
                }
            }
#endif
        }
        flagChunkBase+=chunks;
#if defined(__DAV_C220_CUBE__)
        if(balancedVarlen && role==1 && step+1<pairTasks) {
            // The last StateReady wait has retired; AIC no longer references
            // any record in this task. Flag 6 is pair-local and reserved for
            // this boundary, separate from the per-chunk flags 0..5.
            AscendC::CrossCoreSetFlag<0x2,PIPE_MTE2>(6);
        }
#elif defined(__DAV_C220_VEC__)
        if(balancedVarlen && role==1 && step+1<pairTasks) {
            AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE3>(6);
            // Both AIV lanes have finished S7 and AIC has consumed the last
            // state notification. This pair's ring is now reusable.
            AscendC::IBSet<false>(doneFlags,syncUb,index-2,0);
        }
#endif
        if(!balancedVarlen)
            AscendC::SyncAll<false>();
    }
}
} // namespace KdaForward::Arch22::Chunk32
