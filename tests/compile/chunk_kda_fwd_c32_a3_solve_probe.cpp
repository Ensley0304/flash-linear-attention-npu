// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Isolated S2 Vector instruction probe. Not a production stage launch.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_solve.h"

extern "C" __global__ __vector__ void chunk_kda_fwd_c32_solve_compile_probe(
    GM_ADDR score, GM_ADDR beta, GM_ADDR output)
{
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
}
