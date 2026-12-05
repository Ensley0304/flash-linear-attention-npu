// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
// One MIX kernel launch for the fixed BSND B1/H4-or-H8 C32 candidate.
// This serial schedule establishes the complete dataflow before overlap is
// introduced. Host routing must reject unsupported shapes and dtypes.
#include "kernel_operator.h"
#include "chunk_kda_fwd_32_prepare.h"
#include "chunk_kda_fwd_32_score.h"
#include "chunk_kda_fwd_32_solve.h"
#include "chunk_kda_fwd_32_projection.h"
#include "chunk_kda_fwd_32_update.h"
#include "chunk_kda_fwd_32_y.h"
#include "chunk_kda_fwd_32_delta.h"

namespace KdaForward::Arch22::Chunk32 {
struct FusedTilingData {
    uint64_t nChunks,scaleBf16,gateScaleBits,headNum,seqLen;
    uint64_t hasInitialState,outputFinalState,qkGroup,taskCount,hvNumReal;
    uint64_t blockNum,varlenMode,outTokenMajor,epsilonBits,gateFlags;
    uint64_t cuData[1025];
};

// Cross-core flags have a bounded hardware counter. Rotate each direction
// after fifteen handshakes, as in the existing A5 SyncCV implementation.
__aicore__ inline uint32_t VecReadyFlag(uint32_t chunk,uint32_t stage) {
    return ((chunk*3+stage)/15)&1U;
}
__aicore__ inline uint32_t CubeReadyFlag(uint32_t chunk,uint32_t stage) {
    return 2U+(((chunk*3+stage)/15)&1U);
}
__aicore__ inline uint32_t StateReadyFlag(uint32_t chunk) {
    return 4U+((chunk/15)&1U);
}
// Dedicated flag for the state-lag publications. Ids 0..5 are taken above and each
// 32 B flag slot holds eight words, so 6 and 7 rotate exactly like the others.
__aicore__ inline uint32_t LagReadyFlag(uint32_t chunk) {
    return 6U+((chunk/15)&1U);
}

__aicore__ inline void RunFixed(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR aLog,
    GM_ADDR dtBias,GM_ADDR initialState,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR finalState,GM_ADDR tiling)
{
    const __gm__ FusedTilingData *td =
        reinterpret_cast<const __gm__ FusedTilingData *>(tiling);
#if defined(__DAV_C220_VEC__)
    const uint32_t task=AscendC::GetBlockIdx()/AscendC::GetSubBlockNum();
#else
    const uint32_t task=AscendC::GetBlockIdx();
#endif
    const uint32_t heads=static_cast<uint32_t>(td->headNum);
    const uint32_t head=task%heads;
    const uint32_t seq=task/heads;
    const uint32_t firstToken=static_cast<uint32_t>(td->cuData[seq]);
    const uint32_t endToken=static_cast<uint32_t>(td->cuData[seq+1]);
    const uint32_t chunks=(endToken-firstToken)/Chunk;
    GM_ADDR record=workspace+task*2*RecordBytes;
#if defined(__DAV_C220_CUBE__)
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);
    pipe.InitBuffer(l0a,8*KiB);
    pipe.InitBuffer(l0b,32*KiB);
    pipe.InitBuffer(l0c,L0CBytes);
    AscendC::GlobalTensor<bfloat16_t> p,ma,corr,state,out;
    AscendC::GlobalTensor<float> score,d,delta;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    auto nz=l1.Get<bfloat16_t>();
    auto aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();
    auto cc=l0c.Get<float>();

    for(uint32_t chunk=0;chunk<chunks;++chunk) {
    uint32_t bank=chunk&1;
    GM_ADDR rec=record+bank*RecordBytes;
    GM_ADDR stateSource=record+(chunk==0?0:(bank^1)*RecordBytes)+State;
    p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec));
    ma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec+MA));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec+Ccorr));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+Score));
    d.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+D));
    delta.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+Delta));
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(stateSource));
    uint32_t pb=bank*(PFieldBytes/2),mb=bank*KiB,
             cb=bank*(8*KiB/2),sb=bank*(32*KiB/2),eb=bank*(16*KiB/4);
    if(chunk==0) {
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(chunk,0));
        LoadScoreFactor32(nz[QscoreL1/2+pb],p[QscoreP/2]);
        LoadScoreFactor32(nz[KscorePlusL1/2+pb],p[KscorePlusP/2]);
        LoadScoreFactor32(nz[KscoreMinusL1/2+pb],p[KscoreMinusP/2]);
        ComputeScoreTriangular32(
            nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],
            aa,bb,cc[Short0L0C/4],score);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(chunk,0));
    }

    // S3/S8a use only S0 factors and the previous state. Run them while the
    // owner AIV solves S2; M/A are first needed by S5/S8b below.
    LoadProjectFactor32(nz[QplusL1/2+pb],p[QplusP/2]);
    LoadProjectFactor32(nz[KplusL1/2+pb],p[KplusP/2]);
    LoadProjectFactor32(nz[KresL1/2+pb],p[KresP/2]);
    LoadProjectState128(nz[StateL1/2+sb],state);
    ProjectState32<false>(nz[KplusL1/2+pb],nz[StateL1/2+sb],aa,bb,
                          cc[Short0L0C/4],d);
    // S4 only consumes D. Its Fixpipe is complete here, so let AIV start
    // S4 while Cube computes S8a and waits for the S2 M/A matrices below.
    AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(chunk,1));
    ProjectState32<true>(nz[QplusL1/2+pb],nz[StateL1/2+sb],aa,bb,
                         cc[E0L0C/4+eb],d);
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(chunk,1));
    AscendC::Nd2NzParams small{};
    small.ndNum=1;small.nValue=Chunk;small.dValue=Chunk;
    small.srcDValue=Chunk;small.dstNzNStride=1;small.dstNzC0Stride=Chunk;
    AscendC::DataCopy(nz[ML1/2+mb],ma,small);
    AscendC::DataCopy(nz[AL1/2+mb],ma[(Chunk*Chunk)],small);

    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(chunk,2));
    LoadProjectFactor32(nz[CcorrL1/2+cb],corr);
    ComputeY32(nz[ML1/2+mb],nz[CcorrL1/2+cb],nz[YL1/2+cb],
               aa,bb,cc[Short0L0C/4]);
    ComputeDelta32(nz[KresL1/2+pb],nz[YL1/2+cb],aa,bb,
                   cc[DeltaL0C/4],delta);
    // S8b still reads the original H through retained E; it cannot read
    // the new state produced by S7.
    AccumulateOutput32(nz[AL1/2+mb],nz[YL1/2+cb],aa,bb,
                       cc[E0L0C/4+eb],out[((firstToken+chunk*Chunk)*heads+head)*ValueDim],
                       heads*ValueDim);
    AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(chunk,2));
    // S1(j+1) does not consume state. After the last S8b Fixpipe has
    // released E(j), issue S1 for the prepared next bank while AIV performs
    // S7(j). S3(j+1) still waits for the complete state handoff below.
    if(chunk+1<chunks) {
        uint32_t next=chunk+1,nextBank=bank^1;
        uint32_t nextPb=nextBank*(PFieldBytes/2);
        GM_ADDR nextRec=record+nextBank*RecordBytes;
        p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(nextRec));
        score.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(nextRec+Score));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(next,0));
        LoadScoreFactor32(nz[QscoreL1/2+nextPb],p[QscoreP/2]);
        LoadScoreFactor32(nz[KscorePlusL1/2+nextPb],p[KscorePlusP/2]);
        LoadScoreFactor32(nz[KscoreMinusL1/2+nextPb],p[KscoreMinusP/2]);
        ComputeScoreTriangular32(
            nz[QscoreL1/2+nextPb],nz[KscorePlusL1/2+nextPb],
            nz[KscoreMinusL1/2+nextPb],aa,bb,cc[Short0L0C/4],score);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(next,0));
    }
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(StateReadyFlag(chunk));
    }
#elif defined(__DAV_C220_VEC__)
    uint32_t lane=AscendC::GetSubBlockIdx();
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub,UbBytes);
    AscendC::GlobalTensor<bfloat16_t> qGm,kGm,vGm,p,ma,corr,state;
    AscendC::GlobalTensor<float> gGm,bGm,aGm,dtGm,initialGm,score,d,delta,finalGm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k));
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v));
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(g));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta));
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLog));
    dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dtBias));
    initialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
        initialState+task*KeyDim*ValueDim*sizeof(float)));
    p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(record));
    ma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(record+MA));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(record+Ccorr));
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(record+State));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(record+Score));
    d.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(record+D));
    delta.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(record+Delta));
    finalGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(
        finalState+task*KeyDim*ValueDim*sizeof(float)));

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
    union {uint32_t bits;float value;} scaleBits,lowerBits;
    scaleBits.bits=static_cast<uint32_t>(td->scaleBf16)<<16;
    lowerBits.bits=static_cast<uint32_t>(td->gateScaleBits);
    // Prime the first generation. Later S0(j+1) runs while Cube finishes
    // S5/S6/S8b(j), using the other metadata and GM-record bank.
    if(chunks>0) {
        p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(record));
        PrepareFactors32(ub,qGm,kGm,gGm,bGm,aGm,dtGm,p,
                         firstToken,head,heads,lane,0,scaleBits.value,lowerBits.value);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(0,0));
    }
    for(uint32_t chunk=0;chunk<chunks;++chunk) {
    uint32_t bank=chunk&1;
    GM_ADDR rec=record+bank*RecordBytes;
    p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec));
    ma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec+MA));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec+Ccorr));
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rec+State));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+Score));
    d.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+D));
    delta.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rec+Delta));
    auto currentState=ub.GetWithOffset<bfloat16_t>(8192,StateUb+bank*16*KiB);
    auto nextState=ub.GetWithOffset<bfloat16_t>(8192,StateUb+(bank^1)*16*KiB);
    // The prior S7 has released this metadata bank. Do the next chunk's
    // gate/prefix work while Cube produces the current score. Its prefix
    // lives above the Work slot touched by S2/S4 until factors are emitted.
    if(chunk+1<chunks) {
        PrepareGatePrefix32(ub,gGm,bGm,aGm,dtGm,
                            firstToken+(chunk+1)*Chunk,head,heads,
                            bank^1,lowerBits.value);
    }
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(chunk,0));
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
        auto betas=ub.GetWithOffset<float>(Chunk,MetadataUb+bank*2*KiB);
        AscendC::DataCopy(scores,score,2048);
        SolveScore32(scores,betas,inverse,lower,coefficients,rowCopy,
                     baseIndex,gatherIndex,gathered,negativeBeta,mOut,aOut);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(ma,mOut,1024);
        AscendC::DataCopy(ma[1024],aOut,1024);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(chunk,1));

    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(chunk,1));
    constexpr uint32_t W=WorkUb;
    auto values=ub.GetWithOffset<bfloat16_t>(2048,VUb);
    auto dLocal=ub.GetWithOffset<float>(2048,W);
    auto work4=ub.GetWithOffset<float>(2048,W+8*KiB);
    auto cOut=ub.GetWithOffset<bfloat16_t>(2048,W+16*KiB);
    auto betas=ub.GetWithOffset<float>(Chunk,MetadataUb+bank*2*KiB);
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
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(chunk,2));

    if(chunk+1<chunks) {
        uint32_t nextBank=bank^1;
        p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(
            record+nextBank*RecordBytes));
        PrepareFactors32<true>(ub,qGm,kGm,gGm,bGm,aGm,dtGm,p,
                         firstToken+(chunk+1)*Chunk,head,heads,lane,nextBank,
                         scaleBits.value,lowerBits.value);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(chunk+1,0));
    }

    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(chunk,2));
    auto d64=ub.GetWithOffset<float>(8192,W);
    auto work7=ub.GetWithOffset<float>(8192,W+32*KiB);
    auto rowScale7=ub.GetWithOffset<float>(512,W+64*KiB);
    auto gamma=ub.GetWithOffset<float>(KeyDim,MetadataUb+bank*2*KiB+128);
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
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(StateReadyFlag(chunk));
    }
#endif
}
} // namespace KdaForward::Arch22::Chunk32
