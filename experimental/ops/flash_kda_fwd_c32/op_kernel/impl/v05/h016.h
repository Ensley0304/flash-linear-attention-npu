// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "h010.h"
#include "h014.h"
#include "h008.h"
#include "h005.h"
#include "h024.h"
#ifndef FLC32V05_KDA_C32_PREPARE_QK_BATCH
#define FLC32V05_KDA_C32_PREPARE_QK_BATCH false
#endif

#ifndef FLC32V05_KDA_C32_SCORE_ORDER
#define FLC32V05_KDA_C32_SCORE_ORDER 0
#endif
#ifndef FLC32V05_KDA_NATIVE_GATE_PREINDEX
#define FLC32V05_KDA_NATIVE_GATE_PREINDEX false
#endif

namespace FLC32V05_KdaForward::FLC32V05_Arch22::FLC32V05_Chunk32 {
static_assert(FLC32V05_KDA_C32_SCORE_ORDER>=0 && FLC32V05_KDA_C32_SCORE_ORDER<=2);

// The complete prefix for the next chunk is independent of the current
// score, solve, state and D. Keep it above the 68 KiB Work slot used by
// S2/S4/S7 so it survives those stages without a GM round trip.
__aicore__ inline void PrepareGatePrefix32(
    AscendC::TBuf<AscendC::TPosition::VECCALC> &ub,
    AscendC::GlobalTensor<float> g,
    AscendC::GlobalTensor<float> betaInput,
    AscendC::GlobalTensor<float> aLogInput,
    AscendC::GlobalTensor<float> dtBiasInput,
    uint32_t token, uint32_t head, uint32_t heads,
    uint32_t bank, float lowerBound)
{
    constexpr uint32_t W = WorkUb;
    auto gate = ub.GetWithOffset<float>(Chunk * KeyDim, W + 116 * KiB);
    auto gateScratch = ub.GetWithOffset<float>(Chunk * KeyDim, W + 16 * KiB);
    auto dtBias = ub.GetWithOffset<float>(KeyDim, W + 101 * KiB);
    auto aLog = ub.GetWithOffset<float>(8, W + 101 * KiB + 512);
    auto betaScratch = ub.GetWithOffset<float>(Chunk, W + 101 * KiB + 544);
    auto betaRaw = ub.GetWithOffset<float>(Chunk * 8, W + 102 * KiB);
    const uint32_t metaOffset = MetadataUb + bank * 2 * KiB;
    auto beta = ub.GetWithOffset<float>(Chunk, metaOffset);
    auto gamma = ub.GetWithOffset<float>(KeyDim, metaOffset + 128);
    auto last = ub.GetWithOffset<float>(KeyDim, metaOffset + 640);
    auto anchor = ub.GetWithOffset<float>(KeyDim, metaOffset + 1152);
    AscendC::DataCopy(betaRaw, betaInput[uint64_t(token) * heads],Chunk * heads);
    AscendC::DataCopyParams gateRows{
        static_cast<uint16_t>(Chunk),16,
        static_cast<uint16_t>((heads-1)*16),0};
    AscendC::DataCopy(gate,g[(uint64_t(token)*heads+head)*KeyDim],gateRows);
    AscendC::DataCopy(dtBias, dtBiasInput[head * KeyDim], KeyDim);
    aLog.SetValue(0, aLogInput.GetValue(head));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    auto betaIndices=ub.GetWithOffset<uint32_t>(Chunk,FLC32V05_KDA_NATIVE_GATE_PREINDEX?UbBytes+8*KiB:W+16*KiB);
    if constexpr(FLC32V05_KDA_C32_GATE_INPUT_BATCH) {
        // gateScratch is not live until activation below. Retire Gather
        // before that scratch alias is written by gate activation.
        if constexpr(!FLC32V05_KDA_NATIVE_GATE_PREINDEX)for(uint32_t row=0;row<Chunk;++row)
            betaIndices.SetValue(row,(row*heads+head)*sizeof(float));
    } else {
        for (uint32_t row = 0; row < Chunk; ++row)
            beta.SetValue(row,betaRaw.GetValue(row * heads + head));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    if constexpr(FLC32V05_KDA_C32_GATE_INPUT_BATCH) {
        AscendC::Gather(beta,betaRaw,betaIndices,0,Chunk);
        AscendC::PipeBarrier<PIPE_V>();
    }
    ActivateSafeGatePrefix32(gate, dtBias, aLog, gateScratch,
                             lowerBound, true);
    BuildGateMetadata32(last, anchor, gamma, gate);
    ActivateBeta32(beta, betaScratch);
}

// One of the two AIV lanes of S0. Input q/k/g is BSND, beta is [T,H],
// aLog is [H], and dtBias is [H,128]. Both lanes intentionally read all 32
// gate rows so each has a complete prefix and gamma; Q/K rows are split 16/16.
// Output P consists of six 32x128 BF16 ND matrices in a shared GM record.
// AIV0/1 write disjoint 16-row halves, then the caller signals AIC only after
// the final MTE3 transfer has retired. This stage consumes no state.
template <bool GatePrepared = false, bool PublishScoreEarly = false,
          bool SignalScoreReady = true, uint32_t ScoreOnly = 0>
__aicore__ inline void PrepareFactors32(
    AscendC::TBuf<AscendC::TPosition::VECCALC> &ub,
    AscendC::GlobalTensor<bfloat16_t> q,
    AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,
    AscendC::GlobalTensor<float> betaInput,
    AscendC::GlobalTensor<float> aLogInput,
    AscendC::GlobalTensor<float> dtBiasInput,
    AscendC::GlobalTensor<bfloat16_t> record,
    uint32_t token, uint32_t head, uint32_t heads,
    uint32_t lane, uint32_t bank, float scale, float lowerBound,
    uint32_t scoreReadyFlag = 0
#if defined(FLC32V05_KDA_SUPPLY_TRACE)
    , SupplyTrace *supply = nullptr
#endif
    )
{
    constexpr uint32_t W = WorkUb;
    auto gate = ub.GetWithOffset<float>(Chunk * KeyDim, W + 116 * KiB);
    auto qNorm = ub.GetWithOffset<float>((FLC32V05_KDA_C32_PREPARE_QK_BATCH ? Chunk : Chunk/2)*KeyDim, W + 32 * KiB);
    auto kNorm = ub.GetWithOffset<float>((Chunk / 2) * KeyDim, W + 40 * KiB);
    ScoreFactors16 factors{
        ub.GetWithOffset<bfloat16_t>(2048, W + 48 * KiB),
        ub.GetWithOffset<bfloat16_t>(2048, W + 52 * KiB),
        ub.GetWithOffset<bfloat16_t>(2048, W + 56 * KiB),
        ub.GetWithOffset<bfloat16_t>(2048, W + 60 * KiB),
        ub.GetWithOffset<bfloat16_t>(2048, W + 64 * KiB),
        ub.GetWithOffset<bfloat16_t>(2048, W + 68 * KiB),
    };
    auto exponent = ub.GetWithOffset<float>(2048, W + 72 * KiB);
    auto product = ub.GetWithOffset<float>(2048, W + 80 * KiB);
    auto raw = ub.GetWithOffset<bfloat16_t>(FLC32V05_KDA_C32_PREPARE_QK_BATCH ? 4096 : 2048, W + 88 * KiB);
    auto squares = ub.GetWithOffset<float>(FLC32V05_KDA_C32_PREPARE_QK_BATCH ? 4096 : 2048,
        W + (FLC32V05_KDA_C32_PREPARE_QK_BATCH ? 0 : 92*KiB));
    auto rstd = ub.GetWithOffset<float>(64, W + 100 * KiB);
    auto ones = ub.GetWithOffset<float>(64, W + 100 * KiB + 256);
    auto blocks = ub.GetWithOffset<float>(FLC32V05_KDA_C32_PREPARE_QK_BATCH ? 256 : 128, W + 100 * KiB + 512);
    const uint32_t metaOffset = MetadataUb + bank * 2 * KiB;
    auto last = ub.GetWithOffset<float>(KeyDim, metaOffset + 640);
    auto anchor = ub.GetWithOffset<float>(KeyDim, metaOffset + 1152);
    if constexpr (!GatePrepared) {
        PrepareGatePrefix32(ub,g,betaInput,aLogInput,dtBiasInput,
                            token,head,heads,bank,lowerBound);
    }

#if defined(FLC32V05_KDA_SUPPLY_TRACE)
    if(supply)supply->Mark(lane==0?10:16);
#endif
    // A BF16 head row is 8 x 32 B; retain 16 consecutive token rows in UB.
    AscendC::DataCopyParams qkRows{
        static_cast<uint16_t>(Chunk/2),8,
        static_cast<uint16_t>((heads-1)*8),0};
    uint64_t qkOffset=(uint64_t(token+lane*16)*heads+head)*KeyDim;
    AscendC::DataCopy(raw,q[qkOffset],qkRows);
    if constexpr (FLC32V05_KDA_C32_PREPARE_QK_BATCH) {
        // Distinct adjacent raw tiles: no Vector->MTE2 release edge between
        // Q and K. Neither source is read until both DMA operations retire.
        auto rawK=ub.GetWithOffset<bfloat16_t>(2048,W+92*KiB);
        AscendC::DataCopy(rawK,k[qkOffset],qkRows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        NormalizeQkRows32(qNorm,raw,squares,rstd,ones,blocks,1.0e-6F);
    } else {
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    NormalizeQkRows16(qNorm, raw, squares, rstd, ones, blocks, 1.0e-6F);
    // The next GM->UB transfer reuses raw. PIPE_V alone does not prevent
    // MTE2 from overwriting Q before the last vector read has retired.
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::DataCopy(raw,k[qkOffset],qkRows);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    NormalizeQkRows16(kNorm, raw, squares, rstd, ones, blocks, 1.0e-6F);
    }

#if defined(FLC32V05_KDA_SUPPLY_TRACE)
    if(supply)supply->VectorDone(lane==0?11:17);
#endif
    constexpr uint32_t half = PHalfBytes / sizeof(bfloat16_t);
    if constexpr (PublishScoreEarly) {
#if defined(FLC32V05_KDA_SUPPLY_TRACE)
        if(supply)supply->Mark(lane==0?12:18);
#endif
        BuildScoreOperandsFirst16(qNorm, kNorm,
            gate[lane * 16 * KeyDim], anchor, factors, exponent, product, scale);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[(QscoreP / 2) + lane * half], factors.qScore, half);
        AscendC::DataCopy(record[(KscorePlusP / 2) + lane * half], factors.kScorePlus, half);
        AscendC::DataCopy(record[(KscoreMinusP / 2) + lane * half], factors.kScoreMinus, half);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#if defined(FLC32V05_KDA_SUPPLY_TRACE)
        if(supply)supply->Mark(lane==0?13:19);
#endif
        if constexpr (ScoreOnly==1) {
            auto cq=ub.GetWithOffset<float>(2048,StateUb+lane*16*KiB);
            auto ck=ub.GetWithOffset<float>(2048,StateUb+lane*16*KiB+8*KiB);
            AscendC::Copy(cq.ReinterpretCast<uint32_t>(),qNorm.ReinterpretCast<uint32_t>(),uint64_t(64),uint8_t(32),{1,1,8,8});
            AscendC::Copy(ck.ReinterpretCast<uint32_t>(),kNorm.ReinterpretCast<uint32_t>(),uint64_t(64),uint8_t(32),{1,1,8,8});
            AscendC::PipeBarrier<PIPE_V>();
        }
        if constexpr (SignalScoreReady)
            AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(scoreReadyFlag);
#if defined(FLC32V05_KDA_SUPPLY_TRACE)
        if constexpr (SignalScoreReady) {if(supply)supply->Mark(30);}
#endif
#if defined(FLC32V05_KDA_SUPPLY_TRACE)
        if(supply)supply->Mark(lane==0?14:20);
#endif
        if constexpr (ScoreOnly!=0) return;
        BuildProjectionOperandsAfterScore16(qNorm, kNorm,
            gate[lane * 16 * KeyDim], last, factors, exponent, product, scale);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[(QplusP / 2) + lane * half], factors.qPlus, half);
        AscendC::DataCopy(record[(KplusP / 2) + lane * half], factors.kPlus, half);
        AscendC::DataCopy(record[(KresP / 2) + lane * half], factors.kResidual, half);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#if defined(FLC32V05_KDA_SUPPLY_TRACE)
        if(supply)supply->Mark(lane==0?15:21);
#endif
    } else {
        BuildCenteredScoreFactors16(
            qNorm, kNorm, gate[lane * 16 * KeyDim], last, anchor,
            factors, exponent, product, scale);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[(QscoreP / 2) + lane * half], factors.qScore, half);
        AscendC::DataCopy(record[(KscorePlusP / 2) + lane * half], factors.kScorePlus, half);
        AscendC::DataCopy(record[(KscoreMinusP / 2) + lane * half], factors.kScoreMinus, half);
        AscendC::DataCopy(record[(QplusP / 2) + lane * half], factors.qPlus, half);
        AscendC::DataCopy(record[(KplusP / 2) + lane * half], factors.kPlus, half);
        AscendC::DataCopy(record[(KresP / 2) + lane * half], factors.kResidual, half);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}

#if defined(__DAV_C220_VEC__)
template<bool Cached>
__aicore__ inline void G4ProjectHalf(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> record,uint32_t half,uint32_t bank,float scale)
{
    constexpr uint32_t W=WorkUb;
    const uint32_t nq=Cached ? StateUb+half*16*KiB : W+32*KiB;
    auto qn=ub.GetWithOffset<float>(2048,nq);
    auto kn=ub.GetWithOffset<float>(2048,nq+8*KiB);
    ScoreFactors16 f{
        ub.GetWithOffset<bfloat16_t>(2048,W+48*KiB),ub.GetWithOffset<bfloat16_t>(2048,W+52*KiB),
        ub.GetWithOffset<bfloat16_t>(2048,W+56*KiB),ub.GetWithOffset<bfloat16_t>(2048,W+60*KiB),
        ub.GetWithOffset<bfloat16_t>(2048,W+64*KiB),ub.GetWithOffset<bfloat16_t>(2048,W+68*KiB)};
    auto gate=ub.GetWithOffset<float>(4096,W+116*KiB);
    auto last=ub.GetWithOffset<float>(128,MetadataUb+bank*2*KiB+640);
    auto ex=ub.GetWithOffset<float>(2048,W+72*KiB),prod=ub.GetWithOffset<float>(2048,W+80*KiB);
    BuildProjectionOperandsAfterScore16(qn,kn,gate[half*2048],last,f,ex,prod,scale);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[QplusP/2+half*2048],f.qPlus,2048);
    AscendC::DataCopy(record[KplusP/2+half*2048],f.kPlus,2048);
    AscendC::DataCopy(record[KresP/2+half*2048],f.kResidual,2048);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}
#endif

} // namespace FLC32V05_KdaForward::FLC32V05_Arch22::FLC32V05_Chunk32
