// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#if defined(KDA_PC_TRACE_SAFE) && !defined(KDA_PC_TRACE)
#define KDA_PC_TRACE 1
#endif
// Experimental fixed producer/consumer MIX pair per head. The production
// single-group RunFixed remains the default until all eight gates pass.
#include "chunk_kda_fwd_32.h"
#include "chunk_kda_fwd_32_replay_trace.h"
#include "chunk_kda_fwd_32_slots.h"
#include "chunk_kda_fwd_32_y_inputs_trace.h"
#include "chunk_kda_fwd_32_g4_trace.h"

#ifndef KDA_C32_INDEPENDENT_Y_INPUTS
#define KDA_C32_INDEPENDENT_Y_INPUTS false
#endif

namespace KdaForward::Arch22::Chunk32 {
constexpr uint32_t PcSlots=4;
template<bool BF> struct PcBridgeType {using Type=float;};
template<> struct PcBridgeType<true> {using Type=bfloat16_t;};
constexpr uint32_t PcMetadataBytes=KiB;
constexpr uint32_t PcHeadBytes=PcSlots*(RecordBytes+PcMetadataBytes);
// DAV2201 scalar bypass stores only affect the first 32 B of each 128 B
// segment. One consumer lane writes each epoch, and its producer lane only
// reads it; keep every epoch in a distinct aligned segment.
constexpr uint32_t PcFreeEpochStride=128;
#if defined(KDA_PC_STATE_TRACE)
// Private diagnostic only: its wrapper allocates an extra, inaccessible-to-
// the-public-output tail of 1536 bytes per (sequence, head). Four sparse
// samples each contain an AIC record and two AIV records of 128 bytes.
constexpr uint32_t PcStateTraceTaskBytes=1536;
__aicore__ inline uint32_t PcStateTraceSample(uint32_t chunk)
{
    if(chunk==128) return 0;
    if(chunk==512) return 1;
    if(chunk==1024) return 2;
    if(chunk==2048) return 3;
    return 4;
}
#endif

__aicore__ inline __gm__ int32_t *PcFreeEpochPtr(
    GM_ADDR flagBase,uint32_t aivCount,uint32_t slot,uint32_t producerIndex)
{
    const uint64_t offset=2*PcSlots*aivCount*32ULL+
        (uint64_t(slot)*aivCount+producerIndex)*PcFreeEpochStride;
    return reinterpret_cast<__gm__ int32_t *>(flagBase+offset);
}

__aicore__ inline __gm__ int32_t *PcFactorEpochPtr(
    GM_ADDR flagBase,uint32_t aivCount,uint32_t slot,uint32_t producerIndex)
{
    const uint64_t factorBase=2*PcSlots*aivCount*32ULL+
        uint64_t(PcSlots)*aivCount*PcFreeEpochStride+aivCount*32ULL;
    return reinterpret_cast<__gm__ int32_t *>(flagBase+factorBase+
        (uint64_t(slot)*aivCount+producerIndex)*PcFreeEpochStride);
}

__aicore__ inline __gm__ int32_t *PcSolveEpochPtr(
    GM_ADDR flagBase,uint32_t aivCount,uint32_t slot,uint32_t producerIndex)
{
    const uint64_t solveBase=2*PcSlots*aivCount*32ULL+
        uint64_t(PcSlots)*aivCount*PcFreeEpochStride+aivCount*32ULL+
        uint64_t(PcSlots)*aivCount*PcFreeEpochStride;
    return reinterpret_cast<__gm__ int32_t *>(flagBase+solveBase+
        (uint64_t(slot)*aivCount+producerIndex)*PcFreeEpochStride);
}

// State-lag publication epoch. Lives in the GM flag area after the solve epochs; a
// hardware cross-core flag is not usable here (only six ids exist and both spare
// candidates deadlocked), so this follows the same counter pattern as the others.
__aicore__ inline __gm__ int32_t *PcLagEpochPtr(
    GM_ADDR flagBase,uint32_t aivCount,uint32_t slot,uint32_t producerIndex)
{
    const uint64_t lagBase=2*PcSlots*aivCount*32ULL+
        uint64_t(PcSlots)*aivCount*PcFreeEpochStride+aivCount*32ULL+
        2ULL*uint64_t(PcSlots)*aivCount*PcFreeEpochStride;
    return reinterpret_cast<__gm__ int32_t *>(flagBase+lagBase+
        (uint64_t(slot)*aivCount+producerIndex)*PcFreeEpochStride);
}

__aicore__ inline void PcWaitEpoch(__gm__ int32_t *epoch,uint32_t expected)
{
    while(AscendC::ReadGmBypassDCache<int32_t>(epoch)<int32_t(expected)) {
        // The producer has useful lookahead work before reaching this wait.
        // On a miss, avoid an unbounded dense GM scalar-read stream.
        const uint64_t retry=AscendC::GetSystemCycle()+4;
        while(AscendC::GetSystemCycle()<retry) {}
    }
}

#if defined(__DAV_C220_VEC__)
// A producer lane owns both 16-row halves of one chunk. Gate/prefix is
// evaluated once; the two factor halves reuse the existing 16-row UB tiles.
// The other AIV lane supplies the matching local score-ready counter early.
__aicore__ inline void PcPrepareOwnedFactors(
    AscendC::TBuf<AscendC::TPosition::VECCALC> &ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> betaInput,
    AscendC::GlobalTensor<float> aLogInput,
    AscendC::GlobalTensor<float> dtBiasInput,
    AscendC::GlobalTensor<bfloat16_t> record,
    AscendC::GlobalTensor<float> metadata,
    GM_ADDR flagBase,uint32_t aivCount,uint32_t producerIndex,
    uint32_t slot,uint32_t token,uint32_t head,uint32_t heads,
    uint32_t bank,uint32_t factorEpoch,uint32_t scoreReadyFlag,
    float scale,float lowerBound
#if defined(KDA_SUPPLY_TRACE)
    ,SupplyTrace *supply=nullptr
#endif
#if defined(KDA_G4_TRACE)
    ,G4PhaseTrace* phase=nullptr
#endif
    )
{
#if defined(KDA_SUPPLY_TRACE)
    if(supply)supply->Mark(8);
#endif
#if defined(KDA_G4_TRACE)
    if(phase)phase->Mark(16);
#endif
    PrepareGatePrefix32(ub,g,betaInput,aLogInput,dtBiasInput,
                        token,head,heads,bank,lowerBound);
#if defined(KDA_SUPPLY_TRACE)
    if(supply)supply->VectorDone(9);
#endif
#if defined(KDA_G4_TRACE)
    if(phase)phase->Done(17);
#endif
    if constexpr (KDA_C32_SCORE_ORDER!=0) {
#if defined(KDA_G4_TRACE)
        if(phase)phase->Mark(18);
#endif
        PrepareFactors32<true,true,false,1>(ub,q,k,g,betaInput,aLogInput,dtBiasInput,
            record,token,head,heads,0,bank,scale,lowerBound,scoreReadyFlag);
#if defined(KDA_G4_TRACE)
        if(phase)phase->Done(19);
        if(phase)phase->Mark(20);
#endif
        PrepareFactors32<true,true,true,(KDA_C32_SCORE_ORDER==2 ? 1U : 2U)>(ub,q,k,g,betaInput,aLogInput,dtBiasInput,
            record,token,head,heads,1,bank,scale,lowerBound,scoreReadyFlag);
#if defined(KDA_G4_TRACE)
        if(phase)phase->Done(21);
        if(phase)phase->Mark(22);
#endif
        if constexpr (KDA_C32_SCORE_ORDER==1) {
#if defined(KDA_G4_TRACE)
            if(phase) {phase->Mark(23);phase->Set(42,phase->Peer(0,40));phase->Set(43,phase->Peer(0,41));phase->Set(47,phase->Peer(0,46));}
#endif
            G4ProjectHalf<true>(ub,record,0,bank,scale);
            G4ProjectHalf<false>(ub,record,1,bank,scale);
#if defined(KDA_G4_TRACE)
            if(phase) {phase->Mark(24);phase->Set(44,phase->Peer(0,40));phase->Set(45,phase->Peer(0,41));phase->Set(48,phase->Peer(0,46));}
#endif
        }
    } else {
#if defined(KDA_G4_TRACE)
    if(phase)phase->Mark(18);
#endif
    PrepareFactors32<true,true,false>(ub,q,k,g,betaInput,aLogInput,
        dtBiasInput,record,token,head,heads,0,bank,scale,lowerBound,
        scoreReadyFlag
#if defined(KDA_SUPPLY_TRACE)
        ,supply
#endif
        );
#if defined(KDA_G4_TRACE)
    if(phase)phase->Done(19);
    if(phase)phase->Mark(20);
#endif
    PrepareFactors32<true,true,true>(ub,q,k,g,betaInput,aLogInput,
        dtBiasInput,record,token,head,heads,1,bank,scale,lowerBound,
        scoreReadyFlag
#if defined(KDA_SUPPLY_TRACE)
        ,supply
#endif
        );
    }
#if defined(KDA_G4_TRACE)
    if constexpr(KDA_C32_SCORE_ORDER==0) {if(phase) {phase->Done(21);phase->Mark(22);}}
#endif
    auto betas=ub.GetWithOffset<float>(Chunk,MetadataUb+bank*2*KiB);
    auto gamma=ub.GetWithOffset<float>(KeyDim,
        MetadataUb+bank*2*KiB+128);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(metadata,betas,Chunk);
    AscendC::DataCopy(metadata[Chunk],gamma,KeyDim);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    if constexpr (KDA_C32_SCORE_ORDER!=2) {
    AscendC::WriteGmBypassDCache<int32_t>(
        PcFactorEpochPtr(flagBase,aivCount,slot,producerIndex),
        int32_t(factorEpoch));
    AscendC::WriteGmBypassDCache<int32_t>(
        PcFactorEpochPtr(flagBase,aivCount,slot,producerIndex^1U),
        int32_t(factorEpoch));
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
    }
#if defined(KDA_SUPPLY_TRACE)
    if(supply)supply->Mark(22);
#endif
#if defined(KDA_G4_TRACE)
    if(phase)phase->Mark(25);
#endif
}

__aicore__ inline void PcG4FinishPending(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> record,GM_ADDR flagBase,uint32_t aivCount,
    uint32_t slot,uint32_t producerIndex,uint32_t bank,uint32_t factorEpoch,float scale)
{
    G4ProjectHalf<true>(ub,record,0,bank,scale);
    G4ProjectHalf<true>(ub,record,1,bank,scale);
    AscendC::WriteGmBypassDCache<int32_t>(
        PcFactorEpochPtr(flagBase,aivCount,slot,producerIndex),
        int32_t(factorEpoch));
    AscendC::WriteGmBypassDCache<int32_t>(
        PcFactorEpochPtr(flagBase,aivCount,slot,producerIndex^1U),
        int32_t(factorEpoch));
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
}
#if defined(KDA_G4_SCORE_DUMP)
// Untimed validation only: every real score operand and FP32 S1 result, full T.
__aicore__ inline void G4DumpScoreFields(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    GM_ADDR rec,GM_ADDR dest)
{
    auto bytes=ub.GetWithOffset<uint8_t>(4096,WorkUb);
    AscendC::GlobalTensor<uint8_t> src,dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(rec));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(dest));
    for(uint32_t at=0;at<32*KiB;at+=4096) {
        const uint32_t from=at<24*KiB ? at : Score+(at-24*KiB);
        AscendC::DataCopy(bytes,src[from],4096);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::DataCopy(dst[at],bytes,4096);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    }
}
#endif

#endif

// Private diagnostic modes: 0 FULL, 1 capture, 2 REPLAY_HO, 3 REPLAY_H, 4 Prepare.
// Compact immutable records: Qplus/Kplus/Kres 24KiB, M/A 4KiB, metadata 640B.
// The shifted tensor base preserves P-relative reads; no mutable bridges.
constexpr uint32_t PcReplayBytes=29*KiB;
template <bool FastConsumer, bool LagOutput = false, uint32_t ReplayMode = 0,
          bool BulkCopy = false, bool SlotPipeline = false,
          bool DBf16 = false, bool EarlyGamma = false, bool DeltaBf16 = false>
__aicore__ inline void RunProducerConsumer(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR aLog,
    GM_ADDR dtBias,GM_ADDR initialState,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR finalState,GM_ADDR tiling,GM_ADDR factorStream=nullptr)
{
    static_assert(ReplayMode<=4);
    constexpr bool Replay=ReplayMode==2 || ReplayMode==3;
    constexpr bool Output=ReplayMode!=3;
    const __gm__ FusedTilingData *td=
        reinterpret_cast<const __gm__ FusedTilingData *>(tiling);
    const uint32_t heads=static_cast<uint32_t>(td->headNum);
    const uint32_t sequences=static_cast<uint32_t>(td->taskCount)/heads;
    const bool balancedVarlen=(td->gateFlags&8U)!=0;
    const bool chunkOwner=(td->gateFlags&16U)!=0;
    const bool quartet=(td->gateFlags&128U)!=0;
    const bool factorPrefetch=(td->gateFlags&64U)!=0;
    const uint32_t pairCount=static_cast<uint32_t>(td->blockNum)/2;
#if defined(__DAV_C220_VEC__)
    const uint32_t index=AscendC::GetBlockIdx()
#if defined(KDA_G5_SINGLE_CONSUMER_PROBE)
        +2U
#endif
        ;
    const uint32_t group=index/2;
    const uint32_t lane=AscendC::GetSubBlockIdx();
#else
    const uint32_t group=AscendC::GetBlockIdx()
#if defined(KDA_G5_SINGLE_CONSUMER_PROBE)
        +1U
#endif
        ;
#endif
#if defined(KDA_G5_SINGLE_CONSUMER_PROBE)
    static_assert(ReplayMode==2 || ReplayMode==3,"single-consumer probe requires prepared replay");
#endif
    const uint32_t pair=group/2,role=group&1;
    const uint32_t valuePart=quartet ? (pair&1U) : 0U;
    GM_ADDR recordBase=workspace+(quartet ? pair/2 : pair)*PcHeadBytes;
    GM_ADDR metadataBase=recordBase+PcSlots*RecordBytes;
    const uint64_t flagStart=reinterpret_cast<uint64_t>(
        workspace+(quartet ? heads : pairCount)*PcHeadBytes);
    GM_ADDR flagBase=reinterpret_cast<GM_ADDR>((flagStart+127ULL)&~127ULL);
    AscendC::TPipe pipe;
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);
#if defined(KDA_C32_STATE_LAG)
    // The concat projection doubles K, so L0A needs 32*256*2 B = 16 KiB.
    pipe.InitBuffer(l0a,SlotPipeline ? SlotsL0ABytes : 16*KiB);
#else
    pipe.InitBuffer(l0a,SlotPipeline ? SlotsL0ABytes : 8*KiB);
#endif
    pipe.InitBuffer(l0b,SlotPipeline ? SlotsL0BBytes : 32*KiB);
    pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>();
    auto aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();
    auto cc=l0c.Get<float>();
#if defined(KDA_SUPPLY_TRACE)
    AscendC::TEventID scoreTraceEvent{};if(role==0)scoreTraceEvent=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
#endif
#if defined(KDA_FIXED_PREPARE_TRACE)
    auto inputTraceEvent=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
#endif
#if defined(KDA_G3_TRACE)
    auto g3InputTraceEvent=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
#endif
#if defined(KDA_G4_TRACE)
    AscendC::TEventID g4InputEvent{},g4FixEvent{};
    if(role==0) {g4InputEvent=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();g4FixEvent=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();}
#endif
    ConsumerL0Slots stages;
    if constexpr (SlotPipeline) {if(role==1) stages.Init(aa,bb,cc);}
    AscendC::GlobalTensor<bfloat16_t> p,ma,corr,state,out;
#if defined(KDA_C32_STATE_LAG)
    AscendC::GlobalTensor<bfloat16_t> deltaBf16,stateScaled;
#endif
    AscendC::GlobalTensor<float> score;
    AscendC::GlobalTensor<typename PcBridgeType<DeltaBf16>::Type> delta;
    AscendC::GlobalTensor<typename PcBridgeType<DBf16>::Type> d;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
#elif defined(__DAV_C220_VEC__)
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub,UbBytes);
#if defined(KDA_G4_TRACE)
    G4PhaseTrace g4Phase;
    AscendC::TEventID g4InputEvent{};
    if(role==0) {g4Phase.vec=pipe.AllocEventID<AscendC::HardEvent::V_S>();g4InputEvent=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();}
#endif
#if defined(KDA_SUPPLY_TRACE)
    SupplyTrace producerSupply;
#endif
#if defined(KDA_BRIDGE_STATE_TRACE) && defined(KDA_REPLAY_SPARSE_TRACE)
    AscendC::TEventID scaledTraceEvent{};
    if constexpr (EarlyGamma) {if(role==1) scaledTraceEvent=pipe.AllocEventID<AscendC::HardEvent::V_S>();}
#endif
    AscendC::GlobalTensor<bfloat16_t> qGm,kGm,vGm,p,ma,corr,state;
#if defined(KDA_C32_STATE_LAG)
    // State-lag publications: BF16(gamma*H_prev) and BF16(Delta), kept separate
    // so a consumer can form D without waiting for the combined state.
    AscendC::GlobalTensor<bfloat16_t> stateScaled,deltaBf16;
#endif
    AscendC::GlobalTensor<float> gGm,bGm,aGm,dtGm,initialGm,score,finalGm,metadata;
    AscendC::GlobalTensor<typename PcBridgeType<DeltaBf16>::Type> delta;
    AscendC::GlobalTensor<typename PcBridgeType<DBf16>::Type> d;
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
        flagBase+2*PcSlots*aivCount*32+
        PcSlots*aivCount*PcFreeEpochStride));
    if(balancedVarlen) {
        AscendC::Duplicate(zero,0,8);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        for(uint32_t flagSlot=0;flagSlot<2*PcSlots;++flagSlot)
            AscendC::DataCopy(syncFlags[(flagSlot*aivCount+index)*8],zero,8);
        AscendC::DataCopy(doneFlags[index*8],zero,8);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        if(role==1) {
            for(uint32_t slot=0;slot<PcSlots;++slot)
                AscendC::WriteGmBypassDCache<int32_t>(
                    PcFreeEpochPtr(flagBase,aivCount,slot,
                        quartet ? index : index-2),0);
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
        } else {
            for(uint32_t slot=0;slot<PcSlots;++slot) {
                if(!chunkOwner ||
                   (quartet ? ((slot/2)&1U)==lane : (slot&1U)==lane)) {
                    AscendC::WriteGmBypassDCache<int32_t>(
                        PcFactorEpochPtr(flagBase,aivCount,slot,index),0);
                    if(chunkOwner)
                        AscendC::WriteGmBypassDCache<int32_t>(
                            PcFactorEpochPtr(flagBase,aivCount,slot,index^1U),0);
                }
                AscendC::WriteGmBypassDCache<int32_t>(
                    PcSolveEpochPtr(flagBase,aivCount,slot,index),0);
            }
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
        }
    }
#endif
    if(balancedVarlen)
        AscendC::SyncAll<false>();
    uint32_t flagChunkBase=0,freeEpochBase=0,factorEpochBase=0,
             solveEpochBase=0,lagEpochBase=0;
#if defined(KDA_C32_PAIR_STATS)
    // Per-(pair,role) load-balance probe: busy wall and token count are written to
    // the (otherwise unused in FULL) factors stream so the harness can read them.
    // unit = pair*2+role is computed identically on both core types.
    const uint64_t pairStatsT0=AscendC::GetSystemCycle();
    uint32_t pairStatsChunks=0;
#endif
#if defined(KDA_C32_BALANCE_VARLEN)
    // The stock heads==4 split hands one pair the single long sequence and the other
    // pair the remaining two, which measured 2560 vs 1536 chunks (40% wall spread).
    // Balance by chunk count instead: each pair owns half of the head's chunk range
    // and every pair visits every sequence, taking only its overlapping slice.
    const uint32_t balanceTasks=(balancedVarlen && heads==4) ? sequences : pairTasks;
    uint32_t balanceBase=0,balanceHalfChunks=0,balanceTotalChunks=0;
    if(balancedVarlen && heads==4) {
        balanceBase=static_cast<uint32_t>(td->cuData[0]);
        balanceTotalChunks=(static_cast<uint32_t>(td->cuData[sequences])-balanceBase)/Chunk;
        balanceHalfChunks=balanceTotalChunks/2;
    }
#else
    const uint32_t balanceTasks=pairTasks;
#endif
    for(uint32_t step=0;step<balanceTasks;++step) {
        uint32_t seq=step,head=quartet ? pair/2 : pair;
#if defined(KDA_C32_BALANCE_VARLEN)
        const bool balanceHere=(balancedVarlen && heads==4);
        if(balanceHere) { head=pair % heads; seq=step; }
        else
#endif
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
        uint32_t firstToken=static_cast<uint32_t>(td->cuData[seq]);
        uint32_t endToken=static_cast<uint32_t>(td->cuData[seq+1]);
#if defined(KDA_C32_BALANCE_VARLEN)
        if(balanceHere) {
            const uint32_t cut=balanceBase+balanceHalfChunks*Chunk;
            const uint32_t winFirst=(pair<heads) ? balanceBase : cut;
            const uint32_t winEnd=(pair<heads) ? cut : balanceBase+balanceTotalChunks*Chunk;
            if(firstToken<winFirst) firstToken=winFirst;
            if(endToken>winEnd) endToken=winEnd;
        }
#endif
        const uint32_t chunks=(endToken>firstToken) ? (endToken-firstToken)/Chunk : 0U;
#if defined(KDA_C32_PAIR_STATS)
        pairStatsChunks+=chunks;
#endif
#if defined(KDA_REPLAY_SPARSE_TRACE)
        GM_ADDR replayTail=factorStream+uint64_t(td->seqLen/Chunk)*heads*PcReplayBytes;
        ReplayTrace taskTrace(0);
        taskTrace.sample=4;
        taskTrace.Mark(0);
#endif
#if defined(KDA_PC_TRACE) && defined(__DAV_C220_CUBE__)
        const int64_t cubeTraceStart=AscendC::GetSystemCycle();
        int64_t cubeWaitFactors=0,cubeScore=0,cubeS3=0,cubeS8a=0,
                cubeWaitMA=0,cubeS5ToS8b=0,cubeWaitState=0,cubeS8b=0;
#endif
#if defined(KDA_PC_TRACE) && defined(__DAV_C220_VEC__)
        const int64_t traceStart=AscendC::GetSystemCycle();
        int64_t tracePrepare=0,traceLookahead=0,traceFree=0,
                traceScoreWait=0,traceSolve=0,traceFactorWait=0,
                traceDWait=0,traceCorrect=0,traceSolveWait=0,
                traceDeltaWait=0,traceUpdate=0,traceS7DeltaEnqueue=0,
                traceS7Compute=0,traceS7Store=0,traceS7Notify=0,
                traceS7StatePublish=0,traceS7FreePublish=0;
#endif
#if defined(__DAV_C220_VEC__)
        // Each ring slot owns aligned factor, solve, and FREE epochs per
        // producer AIV lane; task-done still uses a 32 B IB flag.
        // The 4-slot queue can actually lead by four generations only when
        // distinct ready flags can hold four unconsumed notifications.
        if(!balancedVarlen) {
            AscendC::Duplicate(zero,0,8);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            for(uint32_t flagSlot=0;flagSlot<2*PcSlots;++flagSlot)
                AscendC::DataCopy(syncFlags[(flagSlot*aivCount+index)*8],zero,8);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            if(role==1) {
                for(uint32_t freeSlot=0;freeSlot<PcSlots;++freeSlot)
                    AscendC::WriteGmBypassDCache<int32_t>(
                        PcFreeEpochPtr(flagBase,aivCount,freeSlot,
                            quartet ? index : index-2),0);
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
            } else {
                for(uint32_t factorSlot=0;factorSlot<PcSlots;++factorSlot) {
                    if(!chunkOwner ||
                       (quartet ? ((factorSlot/2)&1U)==lane :
                                  (factorSlot&1U)==lane)) {
                        AscendC::WriteGmBypassDCache<int32_t>(
                            PcFactorEpochPtr(flagBase,aivCount,factorSlot,index),0);
                        if(chunkOwner)
                            AscendC::WriteGmBypassDCache<int32_t>(
                                PcFactorEpochPtr(flagBase,aivCount,factorSlot,index^1U),0);
                    }
                    AscendC::WriteGmBypassDCache<int32_t>(
                        PcSolveEpochPtr(flagBase,aivCount,factorSlot,index),0);
                }
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
            }
        } else if(!Replay && ReplayMode!=4 && role==0 && step>0) {
            // The consumer's final S7 has released the pair's record ring.
            AscendC::IBWait<false>(doneFlags,syncUb,index,0);
        }
#endif
        if(!balancedVarlen)
            AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        if(role==1) {
            const uint32_t task=seq*heads+head;
            const uint32_t stateLaneElems=quartet ? 4096U : 8192U;
            initialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                initialState+task*KeyDim*ValueDim*sizeof(float)));
            finalGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                finalState+task*KeyDim*ValueDim*sizeof(float)));
            state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                recordBase+State+(quartet ? valuePart*16*KiB : 0U)));
            auto oldState=ub.GetWithOffset<bfloat16_t>(stateLaneElems,StateUb);
            auto initialLocal=ub.GetWithOffset<float>(8192,WorkUb);
            if(td->hasInitialState && !quartet) {
                AscendC::DataCopy(initialLocal,initialGm[lane*8192],8192);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::Cast(oldState,initialLocal,AscendC::RoundMode::CAST_RINT,8192);
            } else {
                AscendC::Duplicate(oldState,static_cast<bfloat16_t>(0),stateLaneElems);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(state[lane*stateLaneElems],oldState,stateLaneElems);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#if defined(KDA_C32_STATE_LAG)
            if(quartet) {
                // Chunk 0 reads slot 0 of both lag fields before this lane publishes
                // anything, so they must start from zero, exactly like the state does.
                // Before the chunk loop nothing else is live, so WorkUb is safe here.
                auto zeroLag=ub.GetWithOffset<bfloat16_t>(4096,WorkUb);
                AscendC::Duplicate(zeroLag,static_cast<bfloat16_t>(0),4096);
#if defined(KDA_C32_LAG_SENTINEL)
                // Diagnostic: 1.0 in the delta field distinguishes "never written"
                // (0xa5a5 workspace fill) from "written then clobbered".
                AscendC::Duplicate(zeroLag,static_cast<bfloat16_t>(1.0F),4096);
#endif
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::GlobalTensor<bfloat16_t> zScaled,zDelta;
                zScaled.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                    recordBase+StateScaled+valuePart*16*KiB));
                zDelta.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                    recordBase+DeltaBf16Field+valuePart*16*KiB));
#if defined(KDA_C32_LAG_SENTINEL)
                AscendC::DataCopy(zDelta,zeroLag,4096);
                AscendC::Duplicate(zeroLag,static_cast<bfloat16_t>(0),4096);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
                AscendC::DataCopy(zScaled,zeroLag,4096);
#else
                AscendC::DataCopy(zScaled,zeroLag,4096);
                AscendC::DataCopy(zDelta,zeroLag,4096);
#endif
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
            }
#endif
        }
#endif
#if defined(__DAV_C220_CUBE__)
        if constexpr (SlotPipeline) {if(role==1) stages.BeginTask();}
#endif
#if defined(__DAV_C220_VEC__)
        uint32_t g4PendingChunk=0xffffffffU;
#endif
        for(uint32_t chunk=0;chunk<chunks;++chunk) {
            if(quartet && role==0 && (chunk&1U)!=(pair&1U))
                continue;
            const uint32_t slot=chunk%PcSlots,bank=chunk&1;
#if defined(KDA_G5_TRACE)
            GM_ADDR g5Tail=factorStream+uint64_t(td->seqLen/Chunk)*heads*PcReplayBytes;
#if defined(__DAV_C220_CUBE__)
            if constexpr(SlotPipeline) {if(role==1)stages.G5Begin(seq,head,group,chunk,chunks);}
#else
            G5Trace g5Vector;if(role==1)g5Vector.Begin(seq,head,group,lane+1,chunk,chunks);
#endif
#endif
#if defined(KDA_PC_STATE_TRACE)
            const uint32_t stateTraceSample=PcStateTraceSample(chunk);
            int64_t stateTraceT0=0,stateTraceT1=0,stateTraceT2=0,
                    stateTraceT3=0,stateTraceT4=0,stateTraceT5=0,
                    stateTraceT6=0;
#endif
            // Without a whole-grid barrier between independent pair tasks,
            // keep CrossCore flag generations monotonic across their chunks.
            const uint32_t flagOrdinal=balancedVarlen ? flagChunkBase+chunk : chunk;
            // Global token-chunk ordinal includes sequence boundaries; no ring alias.
            GM_ADDR immutable=factorStream+
                (uint64_t(firstToken/Chunk+chunk)*heads+head)*PcReplayBytes;

            GM_ADDR rec=recordBase+slot*RecordBytes;
#if defined(KDA_G3_TRACE)
            YInputsTrace yTrace(factorStream+uint64_t(td->seqLen/Chunk)*heads*PcReplayBytes,
                seq,head,group,
#if defined(__DAV_C220_VEC__)
                lane+1,
#else
                0,
#endif
                chunk,chunks,heads,uint32_t(td->blockNum));
            yTrace.Set(8,solveEpochBase+chunk/PcSlots+1);
#endif
            if constexpr (Replay) { if(role==0) continue; }
            if constexpr (ReplayMode==4) { if(role==1) continue; }
#if defined(KDA_REPLAY_SPARSE_TRACE)
            ReplayTrace replayTrace(chunk);
#endif
            REPLAY_MARK(0);
#if defined(KDA_SLOT_SPARSE_TRACE) && defined(__DAV_C220_CUBE__)
            if constexpr (SlotPipeline) {if(role==1) stages.TraceStart(seq,head,group,chunk);}
#endif
#if defined(__DAV_C220_CUBE__)
            p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(Replay ? immutable-24*KiB : rec));
            ma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(Replay ? immutable+24*KiB : rec+MA));
            corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                rec+Ccorr+(quartet ? valuePart*4*KiB : 0U)));
            score.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+Score));
            d.SetGlobalBuffer(reinterpret_cast<__gm__ typename PcBridgeType<DBf16>::Type *>(
                rec+D+(quartet ? valuePart*8*KiB : 0U)));
            delta.SetGlobalBuffer(reinterpret_cast<__gm__ typename PcBridgeType<DeltaBf16>::Type *>(
                rec+Delta+(quartet ? valuePart*32*KiB : 0U)));
            uint32_t pb=bank*(PFieldBytes/2),mb=bank*KiB,
                     cb=bank*(8*KiB/2),sb=bank*(32*KiB/2),eb=bank*(16*KiB/4);
            if(role==0) {
#if defined(KDA_PC_TRACE)
                int64_t cubeAt=AscendC::GetSystemCycle();
#endif
#if defined(KDA_G4_TRACE)
                G4PhaseTrace scorePhase;scorePhase.Begin(factorStream+uint64_t(td->seqLen/Chunk)*heads*PcReplayBytes,
                    seq,head,group,0,chunk,chunks,heads,uint32_t(td->blockNum));scorePhase.Set(8,KDA_C32_SCORE_ORDER);scorePhase.Mark(16);
#endif
                REPLAY_MARK(1);
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(flagOrdinal,0));
#if defined(KDA_C32_STATE_LAG) && defined(KDA_C32_LAG_EPOCH)
                // Ordering for the lag fields is a GM epoch (see PcLagEpochPtr): the
                // cross-core hardware flags have only six usable ids and both spare
                // candidates deadlocked (6/7 unsupported, stage 2 aliases stage 0).
                // DISABLED: the AIC cannot name the publishing AIV lane without the
                // head/pair/bank->AIV index mapping, so this waited on an epoch nobody
                // wrote and deadlocked. Needs that mapping before it can be enabled.
#if defined(KDA_C32_STATE_LAG) && defined(KDA_C32_LAG_EPOCH)
                // Previous slot's lag fields: both publishing lanes must
                // have added. pair == 2*head+valuePart on both cores, so the
                // counter is keyed by the record and needs no lane mapping.
                if(chunk>0) {
                    const uint32_t lagWant=lagEpochBase+(chunk-1)/PcSlots+1U;
                    PcWaitEpoch(PcLagEpochPtr(flagBase,uint32_t(td->blockNum)*2,
                        (chunk-1)%PcSlots,2*pair),lagWant);
                    PcWaitEpoch(PcLagEpochPtr(flagBase,uint32_t(td->blockNum)*2,
                        (chunk-1)%PcSlots,2*pair+1U),lagWant);
                }
#endif
#endif
#if defined(KDA_FIXED_PREPARE_TRACE)
                if(replayTrace.sample<4) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(inputTraceEvent);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(inputTraceEvent);
                    replayTrace.Mark(19); // score-ready really acquired before input DMA
                }
#endif
#if defined(KDA_PC_TRACE)
                cubeWaitFactors+=AscendC::GetSystemCycle()-cubeAt;
                cubeAt=AscendC::GetSystemCycle();
#endif
                LoadScoreFactor32(nz[QscoreL1/2+pb],p[QscoreP/2]);
                LoadScoreFactor32(nz[KscorePlusL1/2+pb],p[KscorePlusP/2]);
                LoadScoreFactor32(nz[KscoreMinusL1/2+pb],p[KscoreMinusP/2]);
#if defined(KDA_SUPPLY_TRACE)
                if(replayTrace.sample<4) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);replayTrace.Mark(2);
                }
#endif
#if defined(KDA_G4_TRACE)
                if(scorePhase.Active()) {AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(g4InputEvent);AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(g4InputEvent);scorePhase.Mark(17);scorePhase.Set(40,1);AscendC::WriteGmBypassDCache<uint32_t>(scorePhase.Cell(40),1);AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();}
#endif
                ComputeScoreTriangular32(
                    nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],
                    nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score
#if defined(KDA_G4_TRACE)
                    ,scorePhase.Active() ? scorePhase.Cell(46) : nullptr,g4FixEvent
#endif
                    );
#if defined(KDA_SUPPLY_TRACE)
                if(replayTrace.sample<4) {
                    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(scoreTraceEvent);AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(scoreTraceEvent);replayTrace.Mark(3);
                }
#endif
#if defined(KDA_G4_TRACE)
                if(scorePhase.Active()) {AscendC::SetFlag<AscendC::HardEvent::FIX_S>(g4FixEvent);AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(g4FixEvent);scorePhase.Mark(18);scorePhase.Set(41,1);AscendC::WriteGmBypassDCache<uint32_t>(scorePhase.Cell(41),1);AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();}
#endif
                AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(flagOrdinal,0));
#if defined(KDA_G4_TRACE)
                if(scorePhase.Active())scorePhase.Store();
#endif
#if defined(KDA_PC_TRACE)
                cubeScore+=AscendC::GetSystemCycle()-cubeAt;
#endif
                // Score(j) is retired by Fixpipe. Its GM slot remains owned
                // until FREE, so S1(j+1) does not depend on S2(j).
            } else {
#if defined(KDA_PC_TRACE)
                int64_t cubeAt=AscendC::GetSystemCycle();
#endif
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(flagOrdinal,0));
#if defined(KDA_PC_TRACE)
                cubeWaitFactors+=AscendC::GetSystemCycle()-cubeAt;
                cubeAt=AscendC::GetSystemCycle();
#endif
                GM_ADDR previous=recordBase+
                    (chunk==0 ? slot : (chunk-1)%PcSlots)*RecordBytes+State+
                    (quartet ? valuePart*16*KiB : 0U);
                REPLAY_MARK(2);
                state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(previous));
#if defined(KDA_C32_STATE_LAG)
                {
                    GM_ADDR prevRec=recordBase+
                        ((chunk==0 ? slot : (chunk-1)%PcSlots)*RecordBytes);
                    stateScaled.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                        prevRec+StateScaled+(quartet ? valuePart*16*KiB : 0U)));
                    deltaBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                        prevRec+DeltaBf16Field+(quartet ? valuePart*16*KiB : 0U)));
                }
#endif
                if(!factorPrefetch || chunk==0) {
                    if constexpr (Output) LoadProjectFactor32(nz[QplusL1/2+pb],p[QplusP/2]);
                    LoadProjectFactor32(nz[KplusL1/2+pb],p[KplusP/2]);
                    LoadProjectFactor32(nz[KresL1/2+pb],p[KresP/2]);
                }
                REPLAY_MARK(3);
                if(quartet) {
#if !defined(KDA_C32_STATE_LAG)
                    // Under the state-lag path StateL1 is filled from StateScaled instead;
                    // loading both into the same L1 region raced and produced garbage.
                    LoadProjectState128<64>(nz[StateL1/2+sb],state);
#endif
                    if constexpr (SlotPipeline) {
                        stages.LoadD<64>(nz[KplusL1/2+pb],nz[StateL1/2+sb]);
                        stages.IssueD<64,Output>(d);
                        stages.PreloadKres(nz[KresL1/2+pb]);
                    } else {
#if defined(KDA_C32_STATE_LAG)
                    // D = Kplus@StateScaled + Kplus@DeltaBf16 as one k=2K MMAD.
                    LoadProjectState128<64>(nz[StateDeltaL1/2+sb],deltaBf16);
                    LoadProjectState128<64>(nz[StateL1/2+sb],stateScaled);
                    ProjectState32ConcatK<false,64>(nz[KplusL1/2+pb],
                        nz[StateL1/2+sb],nz[StateDeltaL1/2+sb],
                        aa,bb,cc[Short0L0C/4],d);
#else
                    ProjectState32<false,64,BulkCopy>(nz[KplusL1/2+pb],nz[StateL1/2+sb],
                                             aa,bb,cc[Short0L0C/4],d);
#endif
                    }
                } else {
                    LoadProjectState128(nz[StateL1/2+sb],state);
                    if constexpr (SlotPipeline) {
                        stages.LoadD<ValueDim>(nz[KplusL1/2+pb],nz[StateL1/2+sb]);
                        stages.IssueD<ValueDim,Output>(d);
                        stages.PreloadKres(nz[KresL1/2+pb]);
                    } else {
                    ProjectState32<false,ValueDim,BulkCopy>(nz[KplusL1/2+pb],nz[StateL1/2+sb],
                                          aa,bb,cc[Short0L0C/4],d);
                    }
                }
                REPLAY_MARK(4);
                AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(flagOrdinal,1));
#if defined(KDA_PC_TRACE)
                cubeS3+=AscendC::GetSystemCycle()-cubeAt;
                cubeAt=AscendC::GetSystemCycle();
#endif
                if constexpr (Output) {
                if constexpr (SlotPipeline) {
                    if(quartet) stages.IssueE<64>(nz[QplusL1/2+pb],bank);
                    else stages.IssueE<ValueDim>(nz[QplusL1/2+pb],bank);
                } else {
                if(quartet)
                    ProjectState32<true,64,BulkCopy>(nz[QplusL1/2+pb],nz[StateL1/2+sb],
                                            aa,bb,cc[E0L0C/4+eb],d);
                else
                    ProjectState32<true,ValueDim,BulkCopy>(nz[QplusL1/2+pb],nz[StateL1/2+sb],
                                         aa,bb,cc[E0L0C/4+eb],d);
                }
                }
#if defined(KDA_SLOT_SPARSE_TRACE)
                if constexpr (SlotPipeline && !LagOutput) stages.TraceObserveD();
#endif
                REPLAY_MARK(5);
                // The previous output uses the other E/A/Y bank. S3/S8a(j)
                // have already consumed oldState(j), and S5(j) has not yet
                // overwritten the previous Y bank. Complete O(j-1) while
                // the two AIV lanes and producer finish Ccorr/M-A(j).
                if(Output && LagOutput && chunk>0) {
                    const uint32_t prevBank=bank^1U;
                    const uint32_t prevMb=prevBank*KiB;
                    const uint32_t prevCb=prevBank*4*KiB;
                    const uint32_t prevEb=prevBank*(16*KiB/4);
                    if constexpr (SlotPipeline) {
                    if(quartet) stages.IssueOutput<64>(nz[AL1/2+prevMb],
                            out[((firstToken+(chunk-1)*Chunk)*heads+head)*ValueDim+
                                valuePart*64],heads*ValueDim,prevBank,chunk-1);
                    else stages.IssueOutput<ValueDim>(nz[AL1/2+prevMb],
                            out[((firstToken+(chunk-1)*Chunk)*heads+head)*ValueDim],
                            heads*ValueDim,prevBank,chunk-1);
                    } else {
                    if(quartet) AccumulateOutput32<64>(nz[AL1/2+prevMb],
                        nz[YL1/2+prevCb],aa,bb,cc[E0L0C/4+prevEb],
                        out[((firstToken+(chunk-1)*Chunk)*heads+head)*ValueDim+
                            valuePart*64],heads*ValueDim);
                    else AccumulateOutput32<ValueDim>(nz[AL1/2+prevMb],
                        nz[YL1/2+prevCb],aa,bb,cc[E0L0C/4+prevEb],
                        out[((firstToken+(chunk-1)*Chunk)*heads+head)*ValueDim],heads*ValueDim);
                    }
                }
                REPLAY_MARK(6);
#if defined(KDA_SLOT_SPARSE_TRACE)
                // Lag trace must not fence D/E before the independent O(c-1)
                // has been issued. Observation is an upper bound, not busy.
                if constexpr (SlotPipeline && LagOutput) stages.TraceObserveD();
#endif
#if defined(KDA_PC_TRACE)
                cubeS8a+=AscendC::GetSystemCycle()-cubeAt;
                cubeAt=AscendC::GetSystemCycle();
#endif
                // The producer's solve runs concurrently with S3/S8a/S4;
                // only the M/A load and its later consumers wait for it.
#if defined(KDA_FIXED_LAG_TRACE) || defined(KDA_FIXED_PREPARE_TRACE)
                REPLAY_MARK(19);
#endif
                AscendC::Nd2NzParams small{};
                small.ndNum=1;small.nValue=Chunk;small.dValue=Chunk;
                small.srcDValue=Chunk;small.dstNzNStride=1;
                small.dstNzC0Stride=Chunk;
#if defined(KDA_G3_DELAY_CORR)
                // Fixture only: let solve settle before the single probe;
                // CAV holds its real Corr publication substantially longer.
                if(chunk==8) { const uint64_t until=AscendC::GetSystemCycle()+10000;
                    while(AscendC::GetSystemCycle()<until) {} }
#endif
                bool maLoaded=false;
                const uint32_t maOwner=quartet
                    ? 8*head+4*bank+((chunk/2)&1U) : 4*pair+bank;
                const uint32_t maExpected=solveEpochBase+chunk/PcSlots+1;
#if defined(KDA_G3_TRACE)
                yTrace.Mark(16);
                if constexpr (!Replay) yTrace.Set(17,AscendC::ReadGmBypassDCache<int32_t>(
                    PcSolveEpochPtr(flagBase,uint32_t(td->blockNum)*2,slot,maOwner)));
#endif
                if constexpr (KDA_C32_INDEPENDENT_Y_INPUTS) {
                    bool ready=Replay;
                    if constexpr (!Replay) ready=AscendC::ReadGmBypassDCache<int32_t>(
                        PcSolveEpochPtr(flagBase,uint32_t(td->blockNum)*2,slot,maOwner))>=int32_t(maExpected);
                    if(ready) {
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
                        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
                        AscendC::DataCopy(nz[ML1/2+mb],ma,small);
                        if constexpr (Output) AscendC::DataCopy(nz[AL1/2+mb],ma[Chunk*Chunk],small);
                        maLoaded=true;
#if defined(KDA_G3_TRACE)
                        yTrace.Mark(18);
                        if(yTrace.Active()) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(g3InputTraceEvent);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(g3InputTraceEvent);
                            yTrace.Mark(19);yTrace.Set(25,yTrace.Peer(1,34));yTrace.Set(26,yTrace.Peer(2,34));
                        }
#endif
                    }
                }
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(flagOrdinal,1));
#if defined(KDA_FIXED_LAG_TRACE) && defined(KDA_SLOT_SPARSE_TRACE)
                if constexpr (SlotPipeline) stages.TraceObserveCorrReady();
                REPLAY_MARK(20);
#endif
#if defined(KDA_FIXED_PREPARE_TRACE)
                if(replayTrace.sample<4) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(inputTraceEvent);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(inputTraceEvent);
                    replayTrace.Mark(20);
                }
#endif
                REPLAY_MARK(7);
#if defined(KDA_PC_TRACE)
                cubeWaitMA+=AscendC::GetSystemCycle()-cubeAt;
                cubeAt=AscendC::GetSystemCycle();
#endif
                if constexpr (KDA_C32_INDEPENDENT_Y_INPUTS) {
                    if(quartet) LoadProjectFactor32<64>(nz[CcorrL1/2+cb],corr);
                    else LoadProjectFactor32(nz[CcorrL1/2+cb],corr);
#if defined(KDA_G3_TRACE)
                    yTrace.Mark(20);
                    if(yTrace.Active()) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(g3InputTraceEvent);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(g3InputTraceEvent);
                        yTrace.Mark(21);
                        if constexpr (!Replay) yTrace.Set(22,AscendC::ReadGmBypassDCache<int32_t>(
                            PcSolveEpochPtr(flagBase,uint32_t(td->blockNum)*2,slot,maOwner)));
                    }
#endif
                    if(!maLoaded) {
                        if constexpr (!Replay) PcWaitEpoch(PcSolveEpochPtr(
                            flagBase,uint32_t(td->blockNum)*2,slot,maOwner),maExpected);
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
                        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
                        AscendC::DataCopy(nz[ML1/2+mb],ma,small);
                        if constexpr (Output) AscendC::DataCopy(nz[AL1/2+mb],ma[Chunk*Chunk],small);
                    }
                } else {
                    AscendC::DataCopy(nz[ML1/2+mb],ma,small);
                    if constexpr (Output) AscendC::DataCopy(nz[AL1/2+mb],ma[Chunk*Chunk],small);
                }
#if defined(KDA_G3_TRACE)
                yTrace.Set(23,maLoaded);yTrace.Mark(24);yTrace.Store();
#endif
                REPLAY_MARK(8);
                if(quartet) {
                    if constexpr (!KDA_C32_INDEPENDENT_Y_INPUTS) LoadProjectFactor32<64>(nz[CcorrL1/2+cb],corr);
                    if constexpr (SlotPipeline) {
                        stages.LoadY<64>(nz[ML1/2+mb],nz[CcorrL1/2+cb]);
                        stages.IssueY<64,FastConsumer>(nz[YL1/2+cb]);
                        REPLAY_MARK(9);
                        stages.IssueDelta<64>(nz[YL1/2+cb],delta,bank);
                    } else {
                    ComputeY32<64,FastConsumer,BulkCopy>(nz[ML1/2+mb],nz[CcorrL1/2+cb],
                                   nz[YL1/2+cb],aa,bb,cc[Short0L0C/4]);
                    REPLAY_MARK(9);
                    ComputeDelta32<64,BulkCopy>(nz[KresL1/2+pb],nz[YL1/2+cb],aa,bb,
                                       cc[DeltaL0C/4],delta);
                    }
                } else {
                    if constexpr (!KDA_C32_INDEPENDENT_Y_INPUTS) LoadProjectFactor32(nz[CcorrL1/2+cb],corr);
                    if constexpr (SlotPipeline) {
                        stages.LoadY<ValueDim>(nz[ML1/2+mb],nz[CcorrL1/2+cb]);
                        stages.IssueY<ValueDim,FastConsumer>(nz[YL1/2+cb]);
                        REPLAY_MARK(9);
                        stages.IssueDelta<ValueDim>(nz[YL1/2+cb],delta,bank);
                    } else {
                    ComputeY32<ValueDim,FastConsumer,BulkCopy>(nz[ML1/2+mb],nz[CcorrL1/2+cb],
                               nz[YL1/2+cb],aa,bb,cc[Short0L0C/4]);
                    REPLAY_MARK(9);
                    ComputeDelta32<ValueDim,BulkCopy>(nz[KresL1/2+pb],nz[YL1/2+cb],aa,bb,
                                   cc[DeltaL0C/4],delta);
                    }
                }
                REPLAY_MARK(10);
#if defined(KDA_PC_STATE_TRACE)
                if(stateTraceSample<4) stateTraceT0=AscendC::GetSystemCycle();
#endif
#if defined(KDA_PC_TRACE)
                const int64_t outputAt=AscendC::GetSystemCycle();
#endif
                if constexpr (LagOutput)
                    AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(
                        CubeReadyFlag(flagOrdinal,2));
                if(Output && (!LagOutput || chunk+1==chunks)) {
                    if constexpr (SlotPipeline) {
                        if(quartet) stages.IssueOutput<64>(nz[AL1/2+mb],
                            out[((firstToken+chunk*Chunk)*heads+head)*ValueDim+valuePart*64],
                            heads*ValueDim,bank,chunk);
                        else stages.IssueOutput<ValueDim>(nz[AL1/2+mb],
                            out[((firstToken+chunk*Chunk)*heads+head)*ValueDim],heads*ValueDim,bank,chunk);
                    } else {
                    if(quartet)
                        AccumulateOutput32<64>(nz[AL1/2+mb],nz[YL1/2+cb],aa,bb,
                            cc[E0L0C/4+eb],
                            out[((firstToken+chunk*Chunk)*heads+head)*ValueDim+
                                valuePart*64],heads*ValueDim);
                    else
                        AccumulateOutput32(nz[AL1/2+mb],nz[YL1/2+cb],aa,bb,
                            cc[E0L0C/4+eb],
                            out[((firstToken+chunk*Chunk)*heads+head)*ValueDim],
                            heads*ValueDim);
                    }
                }
#if defined(KDA_PC_STATE_TRACE)
                if(stateTraceSample<4) stateTraceT1=AscendC::GetSystemCycle();
#endif
                if constexpr (!LagOutput)
                    AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(
                        CubeReadyFlag(flagOrdinal,2));
                REPLAY_MARK(11);
                if(factorPrefetch && chunk+1<chunks) {
                    const uint32_t nextChunk=chunk+1;
                    const uint32_t nextSlot=nextChunk%PcSlots;
                    const uint32_t nextBank=nextChunk&1U;
                    const uint32_t nextPb=nextBank*(PFieldBytes/2);
                    // Quartet producer groups alternate on chunk parity;
                    // each group's AIV owner alternates every two chunks.
                    const uint32_t producerIndex=quartet
                        ? 8*head+4*(nextChunk&1U)+((nextChunk/2)&1U)
                        : 4*pair+nextBank;
                    const uint32_t producerAivCount=
                        static_cast<uint32_t>(td->blockNum)*2;
                    if constexpr (!Replay) PcWaitEpoch(PcFactorEpochPtr(flagBase,producerAivCount,
                        nextSlot,producerIndex),
                        factorEpochBase+nextChunk/PcSlots+1);
                    AscendC::GlobalTensor<bfloat16_t> nextP;
                    nextP.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                        Replay ? factorStream+(uint64_t(firstToken/Chunk+nextChunk)*heads+head)*PcReplayBytes-24*KiB : recordBase+nextSlot*RecordBytes));
                    if constexpr (Output) LoadProjectFactor32(nz[QplusL1/2+nextPb],nextP[QplusP/2]);
                    LoadProjectFactor32(nz[KplusL1/2+nextPb],nextP[KplusP/2]);
                    LoadProjectFactor32(nz[KresL1/2+nextPb],nextP[KresP/2]);
                    if constexpr (SlotPipeline) stages.PreloadNextInputs<Output>(
                        nz[KplusL1/2+nextPb],nz[QplusL1/2+nextPb],nz[KresL1/2+nextPb]);
                }
                REPLAY_MARK(12);
#if defined(KDA_SLOT_SPARSE_TRACE)
                if constexpr (SlotPipeline) stages.TraceFinishIssued();
#endif
#if defined(KDA_PC_STATE_TRACE)
                if(stateTraceSample<4) stateTraceT2=AscendC::GetSystemCycle();
#endif
#if defined(KDA_PC_TRACE)
                cubeS8b+=AscendC::GetSystemCycle()-outputAt;
                cubeS5ToS8b+=AscendC::GetSystemCycle()-cubeAt;
                cubeAt=AscendC::GetSystemCycle();
#endif
#if defined(KDA_G5_TRACE)
                if constexpr(SlotPipeline)stages.G5StateIssue();
#endif
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(StateReadyFlag(flagOrdinal));
#if defined(KDA_G5_TRACE)
                if constexpr(SlotPipeline)stages.G5Finish(g5Tail,heads,uint32_t(td->blockNum));
#endif
#if defined(KDA_SLOT_SPARSE_TRACE)
                if constexpr (SlotPipeline) {
                    stages.TraceObserveState();
                }
#endif
                REPLAY_MARK(13);
#if defined(KDA_SLOT_SPARSE_TRACE)
                if constexpr (SlotPipeline) {
                    const uint64_t standardTraceBytes=uint64_t(sequences)*heads*td->blockNum*3*5*1024;
                    stages.TraceStore(replayTail+standardTraceBytes,heads,td->blockNum);
                }
#endif
#if defined(KDA_PC_STATE_TRACE)
                if(stateTraceSample<4) {
                    stateTraceT3=AscendC::GetSystemCycle();
                    const uint64_t logicalBytes=uint64_t(td->seqLen)*heads*ValueDim*2;
                    const uint64_t traceOffset=
                        uint64_t(seq*heads+head)*PcStateTraceTaskBytes+
                        uint64_t(stateTraceSample)*384;
                    AscendC::GlobalTensor<int64_t> stateTrace;
                    stateTrace.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(
                        output+logicalBytes+traceOffset));
                    stateTrace.SetValue(0,0x50435341);
                    stateTrace.SetValue(1,int64_t(chunk));
                    stateTrace.SetValue(2,stateTraceT0);
                    stateTrace.SetValue(3,stateTraceT1);
                    stateTrace.SetValue(4,stateTraceT2);
                    stateTrace.SetValue(5,stateTraceT3);
                    stateTrace.SetValue(6,int64_t(seq));
                    stateTrace.SetValue(7,int64_t(head));
                }
#endif
#if defined(KDA_PC_TRACE)
                cubeWaitState+=AscendC::GetSystemCycle()-cubeAt;
#endif
            }
#elif defined(__DAV_C220_VEC__)
            p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(Replay ? immutable-24*KiB : rec));
            ma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(Replay ? immutable+24*KiB : rec+MA));
            corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                rec+Ccorr+(quartet ? valuePart*4*KiB : 0U)));
            state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                rec+State+(quartet ? valuePart*16*KiB : 0U)));
#if defined(KDA_C32_STATE_LAG)
            stateScaled.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                rec+StateScaled+(quartet ? valuePart*16*KiB : 0U)));
            deltaBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                rec+DeltaBf16Field+(quartet ? valuePart*16*KiB : 0U)));
#endif
            score.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+Score));
            d.SetGlobalBuffer(reinterpret_cast<__gm__ typename PcBridgeType<DBf16>::Type *>(
                rec+D+(quartet ? valuePart*8*KiB : 0U)));
            delta.SetGlobalBuffer(reinterpret_cast<__gm__ typename PcBridgeType<DeltaBf16>::Type *>(
                rec+Delta+(quartet ? valuePart*32*KiB : 0U)));
            metadata.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                Replay ? immutable+28*KiB : metadataBase+slot*PcMetadataBytes));
            const uint32_t peer=quartet ? 8*head+4*bank+lane :
                index+(role==0 ? 2 : -int32_t(2));
            const uint32_t solveOwnerLane=quartet ? ((chunk/2)&1U) : bank;
            if(role==0) {
#if defined(KDA_PC_TRACE)
                int64_t traceAt=AscendC::GetSystemCycle();
#endif
                auto betas=ub.GetWithOffset<float>(Chunk,
                    MetadataUb+bank*2*KiB);
                auto gamma=ub.GetWithOffset<float>(KeyDim,
                    MetadataUb+bank*2*KiB+128);
                if(chunkOwner) {
                    // Lane (j&1) owns all 32 factor rows and the solve of
                    // chunk j. Its peer publishes a no-op local score flag
                    // and prepares the whole next chunk concurrently.
                    const bool owner=lane==solveOwnerLane;
                    const uint32_t stride=quartet ? 2U : 1U;
                    const uint32_t initialChunk=quartet ? (pair&1U) : 0U;
                    if(chunk==initialChunk && !owner)
                        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(
                            VecReadyFlag(flagOrdinal,0));
                    if(chunk==initialChunk && owner) {
#if defined(KDA_G4_TRACE)
                        g4Phase.Begin(factorStream+uint64_t(td->seqLen/Chunk)*heads*PcReplayBytes,
                            seq,head,group,lane+1,chunk,chunks,heads,uint32_t(td->blockNum));
                        g4Phase.Set(8,KDA_C32_SCORE_ORDER);
#endif
                        PcPrepareOwnedFactors(ub,qGm,kGm,gGm,bGm,aGm,dtGm,
                            p,metadata,flagBase,aivCount,index,slot,
                            firstToken+chunk*Chunk,head,heads,bank,
                            factorEpochBase+chunk/PcSlots+1,
                            VecReadyFlag(flagOrdinal,0),
                            scaleBits.value,lowerBits.value
#if defined(KDA_SUPPLY_TRACE)
                            ,nullptr
#endif
#if defined(KDA_G4_TRACE)
                            ,&g4Phase
#endif
                            );
                        if constexpr(KDA_C32_SCORE_ORDER==2) g4PendingChunk=chunk;
                    }
                    if(owner && chunk+stride<chunks) {
                        const uint32_t nextOrdinal=balancedVarlen
                            ? flagChunkBase+chunk+stride : chunk+stride;
                        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(
                            VecReadyFlag(nextOrdinal,0));
                    }
#if defined(KDA_PC_TRACE)
                    tracePrepare+=AscendC::GetSystemCycle()-traceAt;
                    traceAt=AscendC::GetSystemCycle();
#endif
                    if(!owner && chunk+stride<chunks) {
                        const uint32_t nextChunk=chunk+stride;
                        const uint32_t nextSlot=nextChunk%PcSlots;
                        const uint32_t nextBank=nextChunk&1U;
#if defined(KDA_SUPPLY_TRACE)
                        producerSupply.Begin(replayTail+uint64_t(sequences)*heads*td->blockNum*3*5*1024,
                            seq,head,group,lane,nextChunk,heads,td->blockNum);producerSupply.Mark(6);
#endif
                        if(nextChunk>=PcSlots) {
#if defined(KDA_PC_TRACE)
                            const int64_t waitAt=AscendC::GetSystemCycle();
#endif
                            if(quartet) {
                                if constexpr (ReplayMode!=4) PcWaitEpoch(PcFreeEpochPtr(flagBase,aivCount,
                                    nextSlot,8*head+2+lane),
                                    freeEpochBase+nextChunk/PcSlots);
                                if constexpr (ReplayMode!=4) PcWaitEpoch(PcFreeEpochPtr(flagBase,aivCount,
                                    nextSlot,8*head+6+lane),
                                    freeEpochBase+nextChunk/PcSlots);
                            } else {
                                if constexpr (ReplayMode!=4) PcWaitEpoch(PcFreeEpochPtr(
                                    flagBase,aivCount,nextSlot,index),
                                    freeEpochBase+nextChunk/PcSlots);
                            }
#if defined(KDA_PC_TRACE)
                            traceFree+=AscendC::GetSystemCycle()-waitAt;
#endif
                        }
#if defined(KDA_SUPPLY_TRACE)
                        producerSupply.Mark(7);
#endif
                        p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
                            recordBase+nextSlot*RecordBytes));
                        metadata.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                            metadataBase+nextSlot*PcMetadataBytes));
                        const uint32_t nextOrdinal=balancedVarlen
                            ? flagChunkBase+nextChunk : nextChunk;
#if defined(KDA_G4_TRACE)
                        g4Phase.Begin(factorStream+uint64_t(td->seqLen/Chunk)*heads*PcReplayBytes,
                            seq,head,group,lane+1,nextChunk,chunks,heads,uint32_t(td->blockNum));
                        g4Phase.Set(8,KDA_C32_SCORE_ORDER);
#endif
                        PcPrepareOwnedFactors(ub,qGm,kGm,gGm,bGm,aGm,dtGm,
                            p,metadata,flagBase,aivCount,index,nextSlot,
                            firstToken+nextChunk*Chunk,head,heads,nextBank,
                            factorEpochBase+nextChunk/PcSlots+1,
                            VecReadyFlag(nextOrdinal,0),
                            scaleBits.value,lowerBits.value
#if defined(KDA_SUPPLY_TRACE)
                            ,&producerSupply
#endif
#if defined(KDA_G4_TRACE)
                            ,&g4Phase
#endif
                            );
                        if constexpr(KDA_C32_SCORE_ORDER==2) g4PendingChunk=nextChunk;
                    }
#if defined(KDA_PC_TRACE)
                    traceLookahead+=AscendC::GetSystemCycle()-traceAt;
                    traceAt=AscendC::GetSystemCycle();
#endif
                } else {
                // Both lanes prepared their own 16 rows of chunk j in the
                // preceding iteration and consumed this slot's FREE credit.
                const bool prefetched=chunk>0;
                if(!prefetched) {
                    if(chunk>=PcSlots) {
#if defined(KDA_PC_TRACE)
                        const int64_t waitAt=AscendC::GetSystemCycle();
#endif
                        if constexpr (ReplayMode!=4) PcWaitEpoch(
                            PcFreeEpochPtr(flagBase,aivCount,slot,index),
                            freeEpochBase+chunk/PcSlots);
#if defined(KDA_PC_TRACE)
                        traceFree+=AscendC::GetSystemCycle()-waitAt;
#endif
                    }
                    if(chunk==0)
                        PrepareFactors32<false,true>(ub,qGm,kGm,gGm,bGm,aGm,dtGm,p,
                            firstToken,head,heads,lane,bank,
                            scaleBits.value,lowerBits.value,VecReadyFlag(flagOrdinal,0));
                    else
                        PrepareFactors32<true,true>(ub,qGm,kGm,gGm,bGm,aGm,dtGm,p,
                            firstToken+chunk*Chunk,head,heads,lane,bank,
                            scaleBits.value,lowerBits.value,VecReadyFlag(flagOrdinal,0));
                }
                if(!prefetched) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::DataCopy(metadata[lane*16],betas[lane*16],16);
                    AscendC::DataCopy(metadata[32+lane*64],gamma[lane*64],64);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::WriteGmBypassDCache<int32_t>(
                        PcFactorEpochPtr(flagBase,aivCount,slot,index),
                        int32_t(factorEpochBase+chunk/PcSlots+1));
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
                }
#if defined(KDA_PC_TRACE)
                tracePrepare+=AscendC::GetSystemCycle()-traceAt;
                traceAt=AscendC::GetSystemCycle();
#endif
                // The next gate prefix is independent of the current score
                // and solve. Use the other metadata bank while S1 runs.
                if(chunk+1<chunks)
                    PrepareGatePrefix32(ub,gGm,bGm,aGm,dtGm,
                        firstToken+(chunk+1)*Chunk,head,heads,
                        bank^1,lowerBits.value);
                const bool prefetchNext=chunk+1<chunks;
                if(prefetchNext) {
                    const uint32_t nextSlot=(chunk+1)%PcSlots;
                    const uint32_t nextBank=bank^1;
                    if(chunk+1>=PcSlots) {
#if defined(KDA_PC_TRACE)
                        const int64_t waitAt=AscendC::GetSystemCycle();
#endif
                        if constexpr (ReplayMode!=4) PcWaitEpoch(
                            PcFreeEpochPtr(flagBase,aivCount,nextSlot,index),
                            freeEpochBase+(chunk+1)/PcSlots);
#if defined(KDA_PC_TRACE)
                        traceFree+=AscendC::GetSystemCycle()-waitAt;
#endif
                    }
                    GM_ADDR nextRec=recordBase+nextSlot*RecordBytes;
                    p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(nextRec));
                    metadata.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
                        metadataBase+nextSlot*PcMetadataBytes));
                    // Publish the score half as soon as its GM write retires.
                    // The other lane does likewise; AIC may run S1(j+1)
                    // while this lane subsequently waits for and solves j.
                    const uint32_t nextOrdinal=balancedVarlen
                        ? flagChunkBase+chunk+1 : chunk+1;
                    PrepareFactors32<true,true>(ub,qGm,kGm,gGm,bGm,aGm,dtGm,p,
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
                    AscendC::WriteGmBypassDCache<int32_t>(
                        PcFactorEpochPtr(flagBase,aivCount,nextSlot,index),
                        int32_t(factorEpochBase+(chunk+1)/PcSlots+1));
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
                }
#if defined(KDA_PC_TRACE)
                traceLookahead+=AscendC::GetSystemCycle()-traceAt;
                traceAt=AscendC::GetSystemCycle();
#endif
                }
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(flagOrdinal,0));
#if defined(KDA_PC_TRACE)
                traceScoreWait+=AscendC::GetSystemCycle()-traceAt;
                traceAt=AscendC::GetSystemCycle();
#endif
                if(lane==solveOwnerLane) {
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
#if defined(KDA_SUPPLY_TRACE)
                    producerSupply.Mark(23);
#endif
#if defined(KDA_G4_TRACE)
                    g4Phase.Mark(30);
#endif
                    AscendC::DataCopy(scores,score,2048);
#if defined(KDA_G4_TRACE)
                    if(g4Phase.Active()) {AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(g4InputEvent);AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(g4InputEvent);g4Phase.Mark(33);}
#endif
#if defined(KDA_SUPPLY_TRACE)
                    if(producerSupply.active) {AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);producerSupply.Mark(24);}
#endif
                    SolveScore32(scores,betas,inverse,lower,coefficients,rowCopy,
                        baseIndex,gatherIndex,gathered,negativeBeta,mOut,aOut);
#if defined(KDA_G4_TRACE)
                    g4Phase.Done(34);
#endif
#if defined(KDA_SUPPLY_TRACE)
#if defined(KDA_FIXED_PREPARE_TRACE)
                    producerSupply.VectorDone(25);
#else
                    producerSupply.Mark(25);
#endif
#endif
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::DataCopy(ma,mOut,1024);
                    AscendC::DataCopy(ma[1024],aOut,1024);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#if defined(KDA_SUPPLY_TRACE)
                    producerSupply.Mark(26);
#endif
#if defined(KDA_G4_TRACE)
                    g4Phase.Mark(35);
#endif
                    if constexpr ((ReplayMode==1 || ReplayMode==4) && KDA_C32_SCORE_ORDER!=2) {
                        auto bytes=ub.GetWithOffset<uint8_t>(4096,WorkUb);
                        AscendC::GlobalTensor<uint8_t> src,dst;
                        src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(rec));
                        dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(immutable));
                        for(uint32_t at=24*KiB;at<52*KiB;at+=4096) {
                            AscendC::DataCopy(bytes,src[at],4096);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                            AscendC::DataCopy(dst[at-24*KiB],bytes,4096);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
                        }
                        src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(
                            metadataBase+slot*PcMetadataBytes));
                        AscendC::DataCopy(bytes,src,640);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                        AscendC::DataCopy(dst[28*KiB],bytes,640);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#if defined(KDA_G4_SCORE_DUMP)
                        G4DumpScoreFields(ub,rec,factorStream+
                            uint64_t(td->seqLen/Chunk)*heads*PcReplayBytes+
                            (uint64_t(firstToken/Chunk+chunk)*heads+head)*32*KiB);
#endif
                    }
#if defined(KDA_G3_DELAY_SOLVE)
                    if(chunk==8) { const uint64_t until=AscendC::GetSystemCycle()+100000;
                        while(AscendC::GetSystemCycle()<until) {} }
#endif
                    AscendC::WriteGmBypassDCache<int32_t>(
                        PcSolveEpochPtr(flagBase,aivCount,slot,index),
                        int32_t(solveEpochBase+chunk/PcSlots+1));
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
#if defined(KDA_G4_TRACE)
                    g4Phase.Mark(36);
#endif
                    if constexpr(KDA_C32_SCORE_ORDER==2) {
                        ASCENDC_ASSERT(g4PendingChunk==chunk, { KERNEL_LOG(KERNEL_ERROR,"G4 pending generation mismatch"); });
#if defined(KDA_G4_TRACE)
                        g4Phase.Mark(23);
#endif
                        PcG4FinishPending(ub,p,flagBase,aivCount,slot,index,bank,
                            factorEpochBase+chunk/PcSlots+1,scaleBits.value);
#if defined(KDA_G4_TRACE)
                        g4Phase.Mark(24);
#endif
                        g4PendingChunk=0xffffffffU;
                    if constexpr (ReplayMode==1 || ReplayMode==4) {
                        auto bytes=ub.GetWithOffset<uint8_t>(4096,WorkUb);
                        AscendC::GlobalTensor<uint8_t> src,dst;
                        src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(rec));
                        dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(immutable));
                        for(uint32_t at=24*KiB;at<52*KiB;at+=4096) {
                            AscendC::DataCopy(bytes,src[at],4096);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                            AscendC::DataCopy(dst[at-24*KiB],bytes,4096);
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
                        }
                        src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(
                            metadataBase+slot*PcMetadataBytes));
                        AscendC::DataCopy(bytes,src,640);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                        AscendC::DataCopy(dst[28*KiB],bytes,640);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#if defined(KDA_G4_SCORE_DUMP)
                        G4DumpScoreFields(ub,rec,factorStream+
                            uint64_t(td->seqLen/Chunk)*heads*PcReplayBytes+
                            (uint64_t(firstToken/Chunk+chunk)*heads+head)*32*KiB);
#endif
                    }
                    }

#if defined(KDA_SUPPLY_TRACE)
                    producerSupply.Mark(27);producerSupply.Store(ub);
#endif
#if defined(KDA_G4_TRACE)
                    g4Phase.Store();
#endif
                }
#if defined(KDA_PC_TRACE)
                traceSolve+=AscendC::GetSystemCycle()-traceAt;
#endif
            } else {
#if defined(KDA_PC_TRACE)
                int64_t traceAt=AscendC::GetSystemCycle();
#endif
                if constexpr (!Replay) PcWaitEpoch(PcFactorEpochPtr(flagBase,aivCount,slot,peer),
                    factorEpochBase+chunk/PcSlots+1);
#if defined(KDA_PC_TRACE)
                traceFactorWait+=AscendC::GetSystemCycle()-traceAt;
#endif
#if defined(KDA_SUPPLY_TRACE)
                replayTrace.Mark(21);
#endif
                auto betas=ub.GetWithOffset<float>(Chunk,MetadataUb+bank*2*KiB);
                auto gamma=ub.GetWithOffset<float>(KeyDim,MetadataUb+bank*2*KiB+128);
                AscendC::DataCopy(betas[lane*16],metadata[lane*16],16);
                AscendC::DataCopy(gamma[lane*64],metadata[32+lane*64],64);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
#if defined(KDA_SUPPLY_TRACE)
                if(replayTrace.sample<4) {AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);replayTrace.Mark(22);}
#endif
                REPLAY_MARK(2);
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(flagOrdinal,0));
                constexpr uint32_t W=WorkUb;
                const uint32_t valueColumns=quartet ? 64U : ValueDim;
                const uint32_t correctionElems=16*valueColumns;
                auto values=ub.GetWithOffset<bfloat16_t>(correctionElems,VUb);
                // V is independent of D. Start its strided GM->UB reads
                // while AIC finishes S3, before waiting for complete D.
                if constexpr (FastConsumer) {
                    for(uint32_t row=0;row<16;++row) {
                        uint64_t source=(uint64_t(firstToken+chunk*Chunk+lane*16+row)*heads+head)*ValueDim+
                                        (quartet ? valuePart*64 : 0U);
                        AscendC::DataCopy(values[row*valueColumns],vGm[source],valueColumns);
                    }
                }
#if defined(KDA_PC_TRACE)
                traceAt=AscendC::GetSystemCycle();
#endif
                REPLAY_MARK(3);
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(flagOrdinal,1));
                REPLAY_MARK(4);
#if defined(KDA_PC_TRACE)
                traceDWait+=AscendC::GetSystemCycle()-traceAt;
                traceAt=AscendC::GetSystemCycle();
#endif
                auto dLocal=ub.GetWithOffset<float>(correctionElems,W);
                auto work4=ub.GetWithOffset<float>(correctionElems,W+8*KiB);
                auto cOut=ub.GetWithOffset<bfloat16_t>(correctionElems,W+16*KiB);
                auto rowScale4=ub.GetWithOffset<float>(128,
                    W+(quartet ? 12U : 20U)*KiB);
                if constexpr (DBf16) {
                    auto dInput=ub.GetWithOffset<bfloat16_t>(correctionElems,W+WorkSlotBytes);
                    AscendC::DataCopy(dInput,d[lane*correctionElems],correctionElems);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::Cast(dLocal,dInput,AscendC::RoundMode::CAST_NONE,correctionElems);
                    AscendC::PipeBarrier<PIPE_V>();
                } else AscendC::DataCopy(dLocal,d[lane*correctionElems],correctionElems);
                if constexpr (!FastConsumer) {
                    for(uint32_t row=0;row<16;++row) {
                        uint64_t source=(uint64_t(firstToken+chunk*Chunk+lane*16+row)*heads+head)*ValueDim+
                                        (quartet ? valuePart*64 : 0U);
                        AscendC::DataCopy(values[row*valueColumns],vGm[source],valueColumns);
                    }
                }
                if(quartet)
                    CorrectValues16Batch64(values,dLocal,betas[lane*16],
                                           work4,rowScale4,cOut);
                else
                    CorrectValues16Batch128(values,dLocal,betas[lane*16],
                                            work4,rowScale4,cOut);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopy(corr[lane*correctionElems],cOut,correctionElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#if defined(KDA_G5_TRACE)
                g5Vector.Mark(16); // Ccorr truly written; no additional wait.
#endif
                REPLAY_MARK(5);
#if defined(KDA_PC_TRACE)
                traceCorrect+=AscendC::GetSystemCycle()-traceAt;
                traceAt=AscendC::GetSystemCycle();
#endif
#if defined(KDA_SUPPLY_TRACE)
                replayTrace.Mark(23);
#endif
#if defined(KDA_G3_TRACE)
                yTrace.Mark(32);
                if constexpr (!Replay) yTrace.Set(33,AscendC::ReadGmBypassDCache<int32_t>(
                    PcSolveEpochPtr(flagBase,aivCount,slot,quartet ? 8*head+4*bank+solveOwnerLane : 4*pair+solveOwnerLane)));
                yTrace.Store();
#endif
#if defined(KDA_G3_DELAY_CORR)
                if(chunk==8) { const uint64_t until=AscendC::GetSystemCycle()+100000;
                    while(AscendC::GetSystemCycle()<until) {} }
#endif
                if(!KDA_C32_INDEPENDENT_Y_INPUTS && !Replay && lane==solveOwnerLane)
                    PcWaitEpoch(PcSolveEpochPtr(flagBase,aivCount,slot,peer),
                        solveEpochBase+chunk/PcSlots+1);
#if defined(KDA_SUPPLY_TRACE)
                replayTrace.Mark(24);
#endif
                REPLAY_MARK(6);
#if defined(KDA_PC_TRACE)
                traceSolveWait+=AscendC::GetSystemCycle()-traceAt;
#endif
                // G3: Ccorr only; M/A is acquired independently by AIC.
                // G1: Ccorr and M/A are both ready. Preserve the local flag
                // counter order: VecReady0 then VecReady1 on both lanes.
#if defined(KDA_G3_TRACE)
                yTrace.Set(34,1);yTrace.Mark(35);yTrace.Store();
#endif
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(flagOrdinal,1));
#if defined(KDA_SUPPLY_TRACE)
                replayTrace.Mark(25);
#endif
#if defined(KDA_PC_TRACE)
                const int64_t freePublishAt=AscendC::GetSystemCycle();
#endif
                // The producer only overwrites its factor/score/M-A fields
                // and metadata on slot reuse. For slot j-1, all those GM
                // reads finished in the preceding iteration. Its State GM
                // read into L1 finished before CubeReady1(j); the two
                // projections of j use that L1 copy. S4(j) has also finished
                // its GM store before VecReady1(j), so release slot j-1 here
                // while Cube computes S5-S8b(j), rather than after S7(j).
                if(!Replay && chunk>=1 && chunk-1+PcSlots<chunks) {
                    const uint32_t released=chunk-1;
                    AscendC::WriteGmBypassDCache<int32_t>(
                        PcFreeEpochPtr(flagBase,aivCount,released%PcSlots,
                            quartet ? index : peer),
                        int32_t(freeEpochBase+released/PcSlots+1));
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
                }
#if defined(KDA_PC_TRACE)
                traceS7FreePublish+=AscendC::GetSystemCycle()-freePublishAt;
                traceAt=AscendC::GetSystemCycle();
#endif
#if defined(KDA_PC_STATE_TRACE)
                if(stateTraceSample<4) stateTraceT0=AscendC::GetSystemCycle();
#endif
                if constexpr (EarlyGamma) {
                    REPLAY_MARK(17);
                const uint32_t stateElems=64*(quartet ? 64U : ValueDim);
                auto currentState=ub.GetWithOffset<bfloat16_t>(stateElems,StateUb+bank*16*KiB);
                auto nextState=ub.GetWithOffset<bfloat16_t>(stateElems,StateUb+(bank^1)*16*KiB);
                auto d64=ub.GetWithOffset<float>(stateElems,W);
                auto work7=ub.GetWithOffset<float>(stateElems,W+32*KiB);
                auto rowScale7=ub.GetWithOffset<float>(512,W+64*KiB);
                    if(quartet) PrepareScaledState64<64>(currentState,gamma[lane*64],work7,rowScale7);
                    else PrepareScaledState64(currentState,gamma[lane*64],work7,rowScale7);
#if defined(KDA_C32_STATE_LAG)
                    // Publish BF16(gamma*H_prev) now: it does not depend on Delta, so a
                    // consumer can start the next chunk's projection a full S6 earlier.
                    {
                        // nextState is not written until FinishState64 below, so it is a
                        // safe cast target here; the work slots are live on alternate chunks.
                        auto scaledOut=nextState;
                        AscendC::Cast(scaledOut,work7,AscendC::RoundMode::CAST_RINT,stateElems);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                        AscendC::DataCopy(stateScaled[lane*stateElems],scaledOut,stateElems);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
                        // The consumer core reads this field, so it needs the same
                        // device-scope fence the state store uses.
                        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
                    }
#endif
                    REPLAY_MARK(18);
#if defined(KDA_BRIDGE_STATE_TRACE) && defined(KDA_REPLAY_SPARSE_TRACE)
                    if(replayTrace.sample<4) AscendC::SetFlag<AscendC::HardEvent::V_S>(scaledTraceEvent);
#endif
                }
                REPLAY_MARK(7);
#if defined(KDA_G5_TRACE)
                g5Vector.Mark(17); // Delta wait issue, not completion.
#endif
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(flagOrdinal,2));
                REPLAY_MARK(8);
#if defined(KDA_PC_STATE_TRACE)
                if(stateTraceSample<4) stateTraceT1=AscendC::GetSystemCycle();
#endif
#if defined(KDA_PC_TRACE)
                traceDeltaWait+=AscendC::GetSystemCycle()-traceAt;
                const int64_t updateAt=AscendC::GetSystemCycle();
                traceAt=AscendC::GetSystemCycle();
#endif
                const uint32_t stateElems=64*(quartet ? 64U : ValueDim);
                auto currentState=ub.GetWithOffset<bfloat16_t>(stateElems,StateUb+bank*16*KiB);
                auto nextState=ub.GetWithOffset<bfloat16_t>(stateElems,StateUb+(bank^1)*16*KiB);
                auto d64=ub.GetWithOffset<float>(stateElems,W);
                auto work7=ub.GetWithOffset<float>(stateElems,W+32*KiB);
                auto rowScale7=ub.GetWithOffset<float>(512,W+64*KiB);
                if constexpr (DeltaBf16) {
                    auto deltaInput=ub.GetWithOffset<bfloat16_t>(stateElems,W+WorkSlotBytes);
                    AscendC::DataCopy(deltaInput,delta[lane*stateElems],stateElems);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::Cast(d64,deltaInput,AscendC::RoundMode::CAST_NONE,stateElems);
                    AscendC::PipeBarrier<PIPE_V>();
                } else AscendC::DataCopy(d64,delta[lane*stateElems],stateElems);
#if defined(KDA_C32_STATE_LAG)
                {
                    auto deltaOut=nextState;
                    AscendC::Cast(deltaOut,d64,AscendC::RoundMode::CAST_RINT,stateElems);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::DataCopy(deltaBf16[lane*stateElems],deltaOut,stateElems);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
                }
#endif
#if defined(KDA_C32_STATE_LAG) && defined(KDA_C32_LAG_EPOCH)
                // Each AIV lane owns its own counter (2*pair+lane, which is exactly this
                // lane's index space); the consumer waits on both. A scalar bypass write
                // does not take part in atomics, so no read-modify-write is used.
                AscendC::WriteGmBypassDCache<int32_t>(
                    PcLagEpochPtr(flagBase,aivCount,slot,2*pair+lane),
                    int32_t(lagEpochBase+chunk/PcSlots+1));
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
#endif
                REPLAY_MARK(9);
#if defined(KDA_PC_STATE_TRACE)
                if(stateTraceSample<4) stateTraceT2=AscendC::GetSystemCycle();
#endif
#if defined(KDA_PC_TRACE)
                traceS7DeltaEnqueue+=AscendC::GetSystemCycle()-traceAt;
                traceAt=AscendC::GetSystemCycle();
#endif
#if defined(KDA_BRIDGE_STATE_TRACE) && defined(KDA_REPLAY_SPARSE_TRACE)
                if(replayTrace.sample<4) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
                    REPLAY_MARK(16); // Delta GM -> UB really completed; scalar observation.
                    if constexpr (EarlyGamma) {
                        REPLAY_MARK(19);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(scaledTraceEvent);
                        REPLAY_MARK(20); // Scaled-state Vector work completed, observed after Delta arrival.
                    }
                }
#endif
                if constexpr (EarlyGamma) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                    if(quartet) FinishState64<64>(d64,work7,nextState);
                    else FinishState64(d64,work7,nextState);
                } else {
                if(quartet)
                    UpdateState64<64>(currentState,d64,gamma[lane*64],
                                      work7,rowScale7,nextState);
                else
                    UpdateState64(currentState,d64,gamma[lane*64],
                                  work7,rowScale7,nextState);
                }
                REPLAY_MARK(10);
#if defined(KDA_PC_STATE_TRACE)
                if(stateTraceSample<4) stateTraceT3=AscendC::GetSystemCycle();
#endif
#if defined(KDA_PC_TRACE)
                traceS7Compute+=AscendC::GetSystemCycle()-traceAt;
                traceAt=AscendC::GetSystemCycle();
#endif
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopy(state[lane*stateElems],nextState,stateElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                REPLAY_MARK(11);
#if defined(KDA_REPLAY_SPARSE_TRACE)
                if(replayTrace.sample<4) {
                    replayTrace.Mark(14);
                    // MTE3_V does not make the scalar clock wait. Reuse
                    // scalar event 0 after the S4 store has retired.
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                    replayTrace.Mark(15);
                }
#endif
#if defined(KDA_PC_STATE_TRACE_DRAIN)
                // Diagnostic A/B at sparse samples only: wait for the state
                // GM store on the existing MTE3_S event ID 0. The production
                // path and event quota remain unchanged.
                if(stateTraceSample<4) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                }
#endif
#if defined(KDA_PC_STATE_TRACE)
                if(stateTraceSample<4) stateTraceT4=AscendC::GetSystemCycle();
#endif
#if defined(KDA_PC_TRACE)
                traceS7Store+=AscendC::GetSystemCycle()-traceAt;
                traceAt=AscendC::GetSystemCycle();
#endif
                if(!quartet && td->outputFinalState && chunk+1==chunks) {
                    AscendC::Cast(work7,nextState,AscendC::RoundMode::CAST_NONE,8192);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::DataCopy(finalGm[lane*8192],work7,8192);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                }
#if defined(KDA_PC_TRACE)
                const int64_t statePublishAt=AscendC::GetSystemCycle();
#endif
#if defined(KDA_PC_STATE_TRACE)
                if(stateTraceSample<4) stateTraceT5=AscendC::GetSystemCycle();
#endif
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(StateReadyFlag(flagOrdinal));
#if defined(KDA_G5_TRACE)
                if(g5Vector.Active()) {
                    // Publish the original notification first; observe its
                    // queued real store only afterwards on the scalar pipe.
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                    g5Vector.Mark(18);g5Vector.Store(g5Tail,heads,uint32_t(td->blockNum));
                }
#endif
                REPLAY_MARK(12);
#if defined(KDA_PC_STATE_TRACE)
                if(stateTraceSample<4) {
                    stateTraceT6=AscendC::GetSystemCycle();
                    const uint64_t logicalBytes=uint64_t(td->seqLen)*heads*ValueDim*2;
                    const uint64_t traceOffset=
                        uint64_t(seq*heads+head)*PcStateTraceTaskBytes+
                        uint64_t(stateTraceSample)*384+uint64_t(1+lane)*128;
                    AscendC::GlobalTensor<int64_t> stateTrace;
                    stateTrace.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(
                        output+logicalBytes+traceOffset));
                    stateTrace.SetValue(0,0x50435356);
                    stateTrace.SetValue(1,int64_t(chunk));
                    stateTrace.SetValue(2,stateTraceT0);
                    stateTrace.SetValue(3,stateTraceT1);
                    stateTrace.SetValue(4,stateTraceT2);
                    stateTrace.SetValue(5,stateTraceT3);
                    stateTrace.SetValue(6,stateTraceT4);
                    stateTrace.SetValue(7,stateTraceT5);
                    stateTrace.SetValue(8,stateTraceT6);
                    stateTrace.SetValue(9,int64_t(seq));
                    stateTrace.SetValue(10,int64_t(head));
                    stateTrace.SetValue(11,int64_t(lane));
                }
#endif
#if defined(KDA_PC_TRACE)
                traceS7StatePublish+=AscendC::GetSystemCycle()-statePublishAt;
                traceS7Notify+=AscendC::GetSystemCycle()-traceAt;
                traceUpdate+=AscendC::GetSystemCycle()-updateAt;
#endif
            }
#endif
#if defined(KDA_REPLAY_SPARSE_TRACE)
            replayTrace.Store(replayTail,heads,td->blockNum,seq,group,
#if defined(__DAV_C220_VEC__)
                1+lane,
#else
                0,
#endif
                head,chunk);
#endif
        }
#if defined(__DAV_C220_CUBE__)
        if constexpr (SlotPipeline) {if(role==1) stages.EndTask();}
#endif
#if defined(KDA_REPLAY_SPARSE_TRACE)
        taskTrace.Mark(1);
        taskTrace.Store(replayTail,heads,td->blockNum,seq,group,
#if defined(__DAV_C220_VEC__)
            1+lane,
#else
            0,
#endif
            head,chunks);
#endif
#if defined(KDA_PC_TRACE) && defined(__DAV_C220_CUBE__)
        const bool traceEnabled=
#if defined(KDA_PC_TRACE_SAFE)
            td->outputFinalState;  // diagnostic build: also covers non-quartet
        const uint64_t cubeRow=0;
        GM_ADDR cubeTraceBase=finalState+uint64_t(group*3)*256;
#else
            true;
        const uint64_t cubeRow=((uint64_t(firstToken+4+role)*heads+head)*ValueDim)/4;
        GM_ADDR cubeTraceBase=output;
#endif
        if(traceEnabled) {
        AscendC::GlobalTensor<int64_t> cubeTrace;
        cubeTrace.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(cubeTraceBase));
        cubeTrace.SetValue(cubeRow+0,0x50435443);
        cubeTrace.SetValue(cubeRow+1,AscendC::GetSystemCycle()-cubeTraceStart);
        cubeTrace.SetValue(cubeRow+2,static_cast<int64_t>(chunks));
        cubeTrace.SetValue(cubeRow+3,cubeWaitFactors);
        cubeTrace.SetValue(cubeRow+4,cubeScore);
        cubeTrace.SetValue(cubeRow+5,cubeS3);
        cubeTrace.SetValue(cubeRow+6,cubeS8a);
        cubeTrace.SetValue(cubeRow+7,cubeWaitMA);
        cubeTrace.SetValue(cubeRow+8,cubeS5ToS8b);
        cubeTrace.SetValue(cubeRow+9,cubeWaitState);
        cubeTrace.SetValue(cubeRow+10,static_cast<int64_t>(seq));
        cubeTrace.SetValue(cubeRow+11,static_cast<int64_t>(pair));
        cubeTrace.SetValue(cubeRow+12,cubeS8b);
#if defined(KDA_PC_TRACE_SAFE)
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
#endif
        }
#endif
#if defined(KDA_PC_TRACE) && defined(__DAV_C220_VEC__)
        const bool traceEnabled=
#if defined(KDA_PC_TRACE_SAFE)
            td->outputFinalState;  // diagnostic build: also covers non-quartet
        const uint64_t row=0;
        GM_ADDR vecTraceBase=finalState+uint64_t(group*3+1+lane)*256;
#else
            true;
        const uint64_t row=((uint64_t(firstToken+2*role+lane)*heads+head)*ValueDim)/4;
        GM_ADDR vecTraceBase=output;
#endif
        if(traceEnabled) {
        AscendC::GlobalTensor<int64_t> trace;
        trace.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(vecTraceBase));
        trace.SetValue(row+0,0x50435452);
        trace.SetValue(row+1,AscendC::GetSystemCycle()-traceStart);
        trace.SetValue(row+2,static_cast<int64_t>(chunks));
        trace.SetValue(row+3,tracePrepare);
        trace.SetValue(row+4,traceLookahead);
        trace.SetValue(row+5,traceFree);
        trace.SetValue(row+6,traceScoreWait);
        trace.SetValue(row+7,traceSolve);
        trace.SetValue(row+8,traceFactorWait);
        trace.SetValue(row+9,traceDWait);
        trace.SetValue(row+10,traceCorrect);
        trace.SetValue(row+11,traceSolveWait);
        trace.SetValue(row+12,traceDeltaWait);
        trace.SetValue(row+13,traceUpdate);
        trace.SetValue(row+14,static_cast<int64_t>(seq));
        trace.SetValue(row+15,static_cast<int64_t>(pair));
        trace.SetValue(row+16,traceS7DeltaEnqueue);
        trace.SetValue(row+17,traceS7Compute);
        trace.SetValue(row+18,traceS7Store);
        trace.SetValue(row+19,traceS7Notify);
        trace.SetValue(row+20,traceS7StatePublish);
        trace.SetValue(row+21,traceS7FreePublish);
#if defined(KDA_PC_TRACE_SAFE)
#if !defined(KDA_C32_ABLATE_DDR_BARRIER)
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
#endif
        }

#endif
        flagChunkBase+=chunks;
        // The accepted fixed segments all have a multiple of four chunks.
        // Each task publishes chunks/PcSlots-1 credits per slot; keeping
        // this base monotonic prevents old epochs crossing task boundaries.
        freeEpochBase+=chunks/PcSlots-1;
        factorEpochBase+=chunks/PcSlots;
        solveEpochBase+=chunks/PcSlots;
#if defined(KDA_C32_STATE_LAG) && defined(KDA_C32_LAG_EPOCH)
        lagEpochBase+=chunks/PcSlots;
#endif
#if defined(__DAV_C220_CUBE__)
        if(!Replay && ReplayMode!=4 && balancedVarlen && role==1 && step+1<balanceTasks) {
            // The last StateReady wait has retired; AIC no longer references
            // any record in this task. Flag 6 is pair-local and reserved for
            // this boundary, separate from the per-chunk flags 0..5.
            AscendC::CrossCoreSetFlag<0x2,PIPE_MTE2>(6);
        }
#elif defined(__DAV_C220_VEC__)
        if(!Replay && ReplayMode!=4 && balancedVarlen && role==1 && step+1<balanceTasks) {
            AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE3>(6);
            // Both AIV lanes have finished S7 and AIC has consumed the last
            // state notification. This pair's ring is now reusable.
            AscendC::IBSet<false>(doneFlags,syncUb,index-2,0);
        }
#endif
        if(!balancedVarlen)
            AscendC::SyncAll<false>();
    }
#if defined(KDA_C32_PAIR_STATS)
    {
        const int32_t busy=static_cast<int32_t>(AscendC::GetSystemCycle()-pairStatsT0);
#if defined(__DAV_C220_CUBE__)
        const uint32_t unit=pair*4U+role*2U;          // AIC has no lane
#else
        const uint32_t unit=pair*4U+role*2U+lane;     // per-AIV-lane probe
#endif
        AscendC::WriteGmBypassDCache<int32_t>(
            reinterpret_cast<__gm__ int32_t *>(factorStream+uint64_t(unit)*32),busy);
        AscendC::WriteGmBypassDCache<int32_t>(
            reinterpret_cast<__gm__ int32_t *>(factorStream+uint64_t(unit)*32+16),
            static_cast<int32_t>(pairStatsChunks));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
#endif
#if defined(__DAV_C220_CUBE__)
    if constexpr (SlotPipeline) {if(role==1) stages.Release();}
#if defined(KDA_SUPPLY_TRACE)
    if(role==0)pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(scoreTraceEvent);
#endif
#if defined(KDA_FIXED_PREPARE_TRACE) && defined(__DAV_C220_CUBE__)
    pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(inputTraceEvent);
#endif
#endif
#if defined(__DAV_C220_VEC__) && defined(KDA_BRIDGE_STATE_TRACE) && defined(KDA_REPLAY_SPARSE_TRACE)
    if constexpr (EarlyGamma) {if(role==1) pipe.ReleaseEventID<AscendC::HardEvent::V_S>(scaledTraceEvent);}
#endif
}
} // namespace KdaForward::Arch22::Chunk32
