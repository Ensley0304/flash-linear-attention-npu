// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// One MIX launch exercises the S1 -> S2 GM handoff and single AIV owner.
// It is only an instruction/synchronization probe, not the full C32 forward.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_score.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_solve.h"

extern "C" __global__ __aicore__ void chunk_kda_fwd_c32_score_solve_mix_probe(
    GM_ADDR qScore, GM_ADDR kScorePlus, GM_ADDR kScoreMinus,
    GM_ADDR beta, GM_ADDR score, GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__DAV_C220_CUBE__)
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1, 48 * 1024);
    pipe.InitBuffer(l0a, 4 * 1024);
    pipe.InitBuffer(l0b, 4 * 1024);
    pipe.InitBuffer(l0c, 4 * 1024);
    AscendC::GlobalTensor<bfloat16_t> qGm, kpGm, kmGm;
    AscendC::GlobalTensor<float> scoreGm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qScore));
    kpGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kScorePlus));
    kmGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kScoreMinus));
    scoreGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(score));
    auto base = l1.Get<bfloat16_t>();
    KdaForward::Arch22::Chunk32::LoadScoreFactor32(base, qGm);
    KdaForward::Arch22::Chunk32::LoadScoreFactor32(base[8192], kpGm);
    KdaForward::Arch22::Chunk32::LoadScoreFactor32(base[16384], kmGm);
    KdaForward::Arch22::Chunk32::ComputeScoreTriangular32(
        base, base[8192], base[16384], l0a.Get<bfloat16_t>(),
        l0b.Get<bfloat16_t>(), l0c.Get<float>(), scoreGm);
    AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(0);
#elif defined(__DAV_C220_VEC__)
    AscendC::CrossCoreWaitFlag<0x2, PIPE_MTE2>(0);
    if (AscendC::GetSubBlockIdx() != 0) return;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 24 * 1024);
    auto scores = ub.GetWithOffset<float>(2048, 0);
    auto betas = ub.GetWithOffset<float>(32, 8192);
    auto inverse = ub.GetWithOffset<float>(1024, 8448);
    auto lower = ub.GetWithOffset<float>(1024, 12544);
    auto broadcast = ub.GetWithOffset<float>(256, 16640);
    auto rowCopy = ub.GetWithOffset<float>(32, 17664);
    auto mOut = ub.GetWithOffset<bfloat16_t>(1024, 17920);
    auto aOut = ub.GetWithOffset<bfloat16_t>(1024, 19968);
    AscendC::GlobalTensor<float> scoreGm, betaGm;
    AscendC::GlobalTensor<bfloat16_t> outGm;
    scoreGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(score));
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    AscendC::DataCopy(scores, scoreGm, 2048);
    AscendC::DataCopy(betas, betaGm, 32);
    KdaForward::Arch22::Chunk32::SolveScore32(
        scores, betas, inverse, lower, broadcast, rowCopy, mOut, aOut);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(outGm, mOut, 1024);
    AscendC::DataCopy(outGm[1024], aOut, 1024);
#endif
}
