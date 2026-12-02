// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// One MIX launch: two AIV S0 producers, Cube S1, one AIV S2 owner.
// This is a synchronization probe, not the production complete forward.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_prepare.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_score.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_solve.h"

extern "C" __global__ __aicore__ void chunk_kda_fwd_c32_prepare_score_solve_mix_probe(
    GM_ADDR q, GM_ADDR k, GM_ADDR g, GM_ADDR beta,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR record, GM_ADDR score, GM_ADDR ma)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace KdaForward::Arch22::Chunk32;
#if defined(__DAV_C220_CUBE__)
#if defined(KDA_PROBE_S0_ONLY)
    return;
#endif
    AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,48*1024);
    pipe.InitBuffer(l0a,4*1024);
    pipe.InitBuffer(l0b,4*1024);
    pipe.InitBuffer(l0c,4*1024);
    AscendC::GlobalTensor<bfloat16_t> p;
    AscendC::GlobalTensor<float> s;
    p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(record));
    s.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(score));
    auto base=l1.Get<bfloat16_t>();
    LoadScoreFactor32(base,p[QscoreP/2]);
    LoadScoreFactor32(base[8192],p[KscorePlusP/2]);
    LoadScoreFactor32(base[16384],p[KscoreMinusP/2]);
    ComputeScoreTriangular32(base,base[8192],base[16384],
        l0a.Get<bfloat16_t>(),l0b.Get<bfloat16_t>(),l0c.Get<float>(),s);
    AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(1);
#if defined(KDA_PROBE_S0_S1_ONLY) || defined(KDA_PROBE_NO_S2_ACK)
    return;
#endif
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(2);
#elif defined(__DAV_C220_VEC__)
    uint32_t lane=AscendC::GetSubBlockIdx();
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub,UbBytes);
    AscendC::GlobalTensor<bfloat16_t> qGm,kGm,p,maGm;
    AscendC::GlobalTensor<float> gGm,bGm,aGm,dtGm,s;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k));
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(g));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta));
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLog));
    dtGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dtBias));
    p.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(record));
    s.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(score));
    maGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ma));
    PrepareFactors32(ub,qGm,kGm,gGm,bGm,aGm,dtGm,p,
                     0,1,4,lane,0,0.08838834764831845F,-5.0F);
#if defined(KDA_PROBE_S0_ONLY)
    return;
#endif
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(0);
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(1);
#if defined(KDA_PROBE_S0_S1_ONLY)
    return;
#endif
    if(lane==0) {
        constexpr uint32_t W=WorkUb;
        auto scores=ub.GetWithOffset<float>(2048,W);
        auto inverse=ub.GetWithOffset<float>(1024,W+8*KiB);
        auto lower=ub.GetWithOffset<float>(1024,W+12*KiB);
        auto broadcast=ub.GetWithOffset<float>(256,W+16*KiB);
        auto rowCopy=ub.GetWithOffset<float>(32,W+17*KiB);
        auto mOut=ub.GetWithOffset<bfloat16_t>(1024,W+18*KiB);
        auto aOut=ub.GetWithOffset<bfloat16_t>(1024,W+20*KiB);
        auto betas=ub.GetWithOffset<float>(Chunk,MetadataUb);
        AscendC::DataCopy(scores,s,2048);
        SolveScore32(scores,betas,inverse,lower,broadcast,rowCopy,mOut,aOut);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(maGm,mOut,1024);
        AscendC::DataCopy(maGm[1024],aOut,1024);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#if !defined(KDA_PROBE_NO_S2_ACK)
    // DAV_2201 mode 0x2 aggregates both AIV contributions. The non-owner
    // contributes immediately; AIC becomes ready only when the owner has
    // completed S2 and contributed its own signal.
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(2);
#endif
#endif
}
