// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Isolated S1 Cube instruction probe. Not registered as a production stage.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_score.h"

extern "C" __global__ __cube__ void chunk_kda_fwd_c32_score_compile_probe(
    GM_ADDR qScore, GM_ADDR kScorePlus, GM_ADDR kScoreMinus, GM_ADDR score)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1, 48 * 1024);
    pipe.InitBuffer(l0a, 4 * 1024);
    pipe.InitBuffer(l0b, 4 * 1024);
    pipe.InitBuffer(l0c, 4 * 1024);
    auto qGm = AscendC::GlobalTensor<bfloat16_t>();
    auto kpGm = AscendC::GlobalTensor<bfloat16_t>();
    auto kmGm = AscendC::GlobalTensor<bfloat16_t>();
    auto scoreGm = AscendC::GlobalTensor<float>();
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qScore));
    kpGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kScorePlus));
    kmGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kScoreMinus));
    scoreGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(score));
    auto l1Base = l1.Get<bfloat16_t>();
    KdaForward::Arch22::Chunk32::LoadScoreFactor32(l1Base, qGm);
    KdaForward::Arch22::Chunk32::LoadScoreFactor32(l1Base[8192], kpGm);
    KdaForward::Arch22::Chunk32::LoadScoreFactor32(l1Base[16384], kmGm);
    KdaForward::Arch22::Chunk32::ComputeScoreTriangular32(
        l1Base, l1Base[8192], l1Base[16384], l0a.Get<bfloat16_t>(),
        l0b.Get<bfloat16_t>(), l0c.Get<float>(), scoreGm);
}
