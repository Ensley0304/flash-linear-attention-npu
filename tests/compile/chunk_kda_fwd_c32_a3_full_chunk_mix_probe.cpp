// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// One MIX launch covering two BSND chunks/head with the state recurrence.
// Development probe; production routing and long-sequence scale remain open.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_prepare.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_score.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_solve.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_projection.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_update.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_y.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_delta.h"

extern "C" __global__ __aicore__ void chunk_kda_fwd_c32_full_chunk_mix_probe(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR aLog,
    GM_ADDR dtBias,GM_ADDR initialState,GM_ADDR record,GM_ADDR output,GM_ADDR finalState)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace KdaForward::Arch22::Chunk32;
#if defined(__DAV_C220_CUBE__)
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);
    pipe.InitBuffer(l0a,8*KiB);
    pipe.InitBuffer(l0b,8*KiB);
    pipe.InitBuffer(l0c,L0CBytes);
    AscendC::GlobalTensor<bfloat16_t> p,ma,corr,state,out;
    AscendC::GlobalTensor<float> score,d,delta;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    auto nz=l1.Get<bfloat16_t>();
    auto aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();
    auto cc=l0c.Get<float>();

    for(uint32_t chunk=0;chunk<2;++chunk) {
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
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(0);
    LoadScoreFactor32(nz[QscoreL1/2+pb],p[QscoreP/2]);
    LoadScoreFactor32(nz[KscorePlusL1/2+pb],p[KscorePlusP/2]);
    LoadScoreFactor32(nz[KscoreMinusL1/2+pb],p[KscoreMinusP/2]);
    ComputeScoreTriangular32(
        nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],
        aa,bb,cc[Short0L0C/4],score);
    AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(1);

    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(2);
    AscendC::Nd2NzParams small{};
    small.ndNum=1;small.nValue=Chunk;small.dValue=Chunk;
    small.srcDValue=Chunk;small.dstNzNStride=1;small.dstNzC0Stride=Chunk;
    AscendC::DataCopy(nz[ML1/2+mb],ma,small);
    AscendC::DataCopy(nz[AL1/2+mb],ma[(Chunk*Chunk)],small);
    LoadProjectFactor32(nz[QplusL1/2+pb],p[QplusP/2]);
    LoadProjectFactor32(nz[KplusL1/2+pb],p[KplusP/2]);
    LoadProjectFactor32(nz[KresL1/2+pb],p[KresP/2]);
    LoadProjectState128(nz[StateL1/2+sb],state);
    ProjectState32<false>(nz[KplusL1/2+pb],nz[StateL1/2+sb],aa,bb,
                          cc[Short0L0C/4],d);
    ProjectState32<true>(nz[QplusL1/2+pb],nz[StateL1/2+sb],aa,bb,
                         cc[E0L0C/4+eb],d);
    AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(3);

    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(4);
    LoadProjectFactor32(nz[CcorrL1/2+cb],corr);
    ComputeY32(nz[ML1/2+mb],nz[CcorrL1/2+cb],nz[YL1/2+cb],
               aa,bb,cc[Short0L0C/4]);
    ComputeDelta32(nz[KresL1/2+pb],nz[YL1/2+cb],aa,bb,
                   cc[DeltaL0C/4],delta);
    // S8b still reads the original H through retained E; it cannot read
    // the new state produced by S7.
    AccumulateOutput32(nz[AL1/2+mb],nz[YL1/2+cb],aa,bb,
                       cc[E0L0C/4+eb],out[(chunk*Chunk*4+1)*ValueDim],4*ValueDim);
    AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(5);
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(6);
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
    initialGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(initialState));
    p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(record));
    ma.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(record+MA));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(record+Ccorr));
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(record+State));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(record+Score));
    d.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(record+D));
    delta.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(record+Delta));
    finalGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(finalState));

    auto oldState=ub.GetWithOffset<bfloat16_t>(8192,StateUb);
    auto initialLocal=ub.GetWithOffset<float>(8192,WorkUb);
    AscendC::DataCopy(initialLocal,initialGm[lane*8192],8192);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Cast(oldState,initialLocal,AscendC::RoundMode::CAST_RINT,8192);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(state[lane*8192],oldState,8192);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    for(uint32_t chunk=0;chunk<2;++chunk) {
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
    PrepareFactors32(ub,qGm,kGm,gGm,bGm,aGm,dtGm,p,
                     chunk*Chunk,1,4,lane,bank,0.08838834764831845F,-5.0F);
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(0);

    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(1);
    if(lane==bank) {
        constexpr uint32_t W=WorkUb;
        auto scores=ub.GetWithOffset<float>(2048,W);
        auto inverse=ub.GetWithOffset<float>(1024,W+8*KiB);
        auto lower=ub.GetWithOffset<float>(1024,W+12*KiB);
        auto broadcast=ub.GetWithOffset<float>(256,W+16*KiB);
        auto rowCopy=ub.GetWithOffset<float>(32,W+17*KiB);
        auto baseIndex=ub.GetWithOffset<int32_t>(32,W+22*KiB);
        auto gatherIndex=ub.GetWithOffset<int32_t>(32,W+22*KiB+128);
        auto column=ub.GetWithOffset<float>(32,W+22*KiB+256);
        auto negativeBeta=ub.GetWithOffset<float>(32,W+22*KiB+384);
        auto mOut=ub.GetWithOffset<bfloat16_t>(1024,W+18*KiB);
        auto aOut=ub.GetWithOffset<bfloat16_t>(1024,W+20*KiB);
        auto betas=ub.GetWithOffset<float>(Chunk,MetadataUb+bank*2*KiB);
        AscendC::DataCopy(scores,score,2048);
        SolveScore32(scores,betas,inverse,lower,broadcast,rowCopy,
                     baseIndex,gatherIndex,column,negativeBeta,mOut,aOut);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(ma,mOut,1024);
        AscendC::DataCopy(ma[1024],aOut,1024);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(2);

    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(3);
    constexpr uint32_t W=WorkUb;
    auto values=ub.GetWithOffset<bfloat16_t>(2048,VUb);
    auto dLocal=ub.GetWithOffset<float>(2048,W);
    auto work4=ub.GetWithOffset<float>(2048,W+8*KiB);
    auto cOut=ub.GetWithOffset<bfloat16_t>(2048,W+16*KiB);
    auto betas=ub.GetWithOffset<float>(Chunk,MetadataUb+bank*2*KiB);
    AscendC::DataCopy(dLocal,d[lane*2048],2048);
    for(uint32_t row=0;row<16;++row) {
        uint64_t source=(uint64_t(chunk*Chunk+lane*16+row)*4+1)*ValueDim;
        AscendC::DataCopy(values[row*ValueDim],vGm[source],ValueDim);
    }
    CorrectValues16(values,dLocal,betas[lane*16],work4,cOut);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(corr[lane*2048],cOut,2048);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(4);

    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(5);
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
    if(chunk==1) {
    AscendC::Cast(work7,nextState,AscendC::RoundMode::CAST_NONE,8192);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(finalGm[lane*8192],work7,8192);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(6);
    }
#endif
}
