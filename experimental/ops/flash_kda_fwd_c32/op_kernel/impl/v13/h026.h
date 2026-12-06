// Generated tail-only input-copy sibling; original arithmetic/signals retained.
#pragma once
#include "h014.h"
namespace FLC32V13_KdaForward::FLC32V13_Arch22::FLC32V13_Chunk32::FLC32V13_NativeTail {
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PrepareGatePrefix32Unaligned(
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
    AscendC::DataCopyExtParams betaCopy{1,uint32_t(Chunk*heads*sizeof(float)),0,0,0};
    AscendC::DataCopyPadExtParams<float> betaPad{false,0,0,0.0F};
    AscendC::DataCopyPad(betaRaw,betaInput[uint64_t(token)*heads],betaCopy,betaPad);
    AscendC::DataCopyParams gateRows{
        static_cast<uint16_t>(Chunk),16,
        static_cast<uint16_t>((heads-1)*16),0};
    AscendC::DataCopy(gate,g[(uint64_t(token)*heads+head)*KeyDim],gateRows);
    AscendC::DataCopy(dtBias, dtBiasInput[head * KeyDim], KeyDim);
    AscendC::DataCopyExtParams logCopy{1,sizeof(float),0,0,0};
    AscendC::DataCopyPadExtParams<float> logPad{true,0,7,0.0F};
    AscendC::DataCopyPad(aLog,aLogInput[head],logCopy,logPad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    auto betaIndices=ub.GetWithOffset<uint32_t>(Chunk,FLC32V13_KDA_NATIVE_GATE_PREINDEX?UbBytes+8*KiB:W+16*KiB);
    if constexpr(FLC32V13_KDA_C32_GATE_INPUT_BATCH) {
        // gateScratch is not live until activation below. Retire Gather
        // before that scratch alias is written by gate activation.
        if constexpr(!FLC32V13_KDA_NATIVE_GATE_PREINDEX)for(uint32_t row=0;row<Chunk;++row)
            betaIndices.SetValue(row,(row*heads+head)*sizeof(float));
    } else {
        for (uint32_t row = 0; row < Chunk; ++row)
            beta.SetValue(row,betaRaw.GetValue(row * heads + head));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    if constexpr(FLC32V13_KDA_C32_GATE_INPUT_BATCH) {
        AscendC::Gather(beta,betaRaw,betaIndices,0,Chunk);
        AscendC::PipeBarrier<PIPE_V>();
    }
    ActivateSafeGatePrefix32(gate, dtBias, aLog, gateScratch,
                             lowerBound, true);
    BuildGateMetadata32(last, anchor, gamma, gate);
    ActivateBeta32(beta, betaScratch);
}
__aicore__ inline void PcPrepareOwnedFactorsUnaligned(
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
#if defined(FLC32V13_KDA_SUPPLY_TRACE)
    ,SupplyTrace *supply=nullptr
#endif
#if defined(FLC32V13_KDA_G4_TRACE)
    ,G4PhaseTrace* phase=nullptr
#endif
    )
{
#if defined(FLC32V13_KDA_SUPPLY_TRACE)
    if(supply)supply->Mark(8);
#endif
#if defined(FLC32V13_KDA_G4_TRACE)
    if(phase)phase->Mark(16);
#endif
    PrepareGatePrefix32Unaligned(ub,g,betaInput,aLogInput,dtBiasInput,
                        token,head,heads,bank,lowerBound);
#if defined(FLC32V13_KDA_SUPPLY_TRACE)
    if(supply)supply->VectorDone(9);
#endif
#if defined(FLC32V13_KDA_G4_TRACE)
    if(phase)phase->Done(17);
#endif
    if constexpr (FLC32V13_KDA_C32_SCORE_ORDER!=0) {
#if defined(FLC32V13_KDA_G4_TRACE)
        if(phase)phase->Mark(18);
#endif
        PrepareFactors32<true,true,false,1>(ub,q,k,g,betaInput,aLogInput,dtBiasInput,
            record,token,head,heads,0,bank,scale,lowerBound,scoreReadyFlag);
#if defined(FLC32V13_KDA_G4_TRACE)
        if(phase)phase->Done(19);
        if(phase)phase->Mark(20);
#endif
        PrepareFactors32<true,true,true,(FLC32V13_KDA_C32_SCORE_ORDER==2 ? 1U : 2U)>(ub,q,k,g,betaInput,aLogInput,dtBiasInput,
            record,token,head,heads,1,bank,scale,lowerBound,scoreReadyFlag);
#if defined(FLC32V13_KDA_G4_TRACE)
        if(phase)phase->Done(21);
        if(phase)phase->Mark(22);
#endif
        if constexpr (FLC32V13_KDA_C32_SCORE_ORDER==1) {
#if defined(FLC32V13_KDA_G4_TRACE)
            if(phase) {phase->Mark(23);phase->Set(42,phase->Peer(0,40));phase->Set(43,phase->Peer(0,41));phase->Set(47,phase->Peer(0,46));}
#endif
            G4ProjectHalf<true>(ub,record,0,bank,scale);
            G4ProjectHalf<false>(ub,record,1,bank,scale);
#if defined(FLC32V13_KDA_G4_TRACE)
            if(phase) {phase->Mark(24);phase->Set(44,phase->Peer(0,40));phase->Set(45,phase->Peer(0,41));phase->Set(48,phase->Peer(0,46));}
#endif
        }
    } else {
#if defined(FLC32V13_KDA_G4_TRACE)
    if(phase)phase->Mark(18);
#endif
    PrepareFactors32<true,true,false>(ub,q,k,g,betaInput,aLogInput,
        dtBiasInput,record,token,head,heads,0,bank,scale,lowerBound,
        scoreReadyFlag
#if defined(FLC32V13_KDA_SUPPLY_TRACE)
        ,supply
#endif
        );
#if defined(FLC32V13_KDA_G4_TRACE)
    if(phase)phase->Done(19);
    if(phase)phase->Mark(20);
#endif
    PrepareFactors32<true,true,true>(ub,q,k,g,betaInput,aLogInput,
        dtBiasInput,record,token,head,heads,1,bank,scale,lowerBound,
        scoreReadyFlag
#if defined(FLC32V13_KDA_SUPPLY_TRACE)
        ,supply
#endif
        );
    }
#if defined(FLC32V13_KDA_G4_TRACE)
    if constexpr(FLC32V13_KDA_C32_SCORE_ORDER==0) {if(phase) {phase->Done(21);phase->Mark(22);}}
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
    if constexpr (FLC32V13_KDA_C32_SCORE_ORDER!=2) {
    AscendC::WriteGmBypassDCache<int32_t>(
        PcFactorEpochPtr(flagBase,aivCount,slot,producerIndex),
        int32_t(factorEpoch));
    AscendC::WriteGmBypassDCache<int32_t>(
        PcFactorEpochPtr(flagBase,aivCount,slot,producerIndex^1U),
        int32_t(factorEpoch));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
#if defined(FLC32V13_KDA_SUPPLY_TRACE)
    if(supply)supply->Mark(22);
#endif
#if defined(FLC32V13_KDA_G4_TRACE)
    if(phase)phase->Mark(25);
#endif
}
#endif
}
