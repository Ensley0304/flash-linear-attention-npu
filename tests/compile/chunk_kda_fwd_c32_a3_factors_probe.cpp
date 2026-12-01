// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Compile-only DAV_2201 probe; never register or launch this kernel.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_factors.h"

extern "C" __global__ __vector__ void chunk_kda_fwd_c32_factors_compile_probe(
    GM_ADDR q, GM_ADDR k, GM_ADDR prefix, GM_ADDR anchor, GM_ADDR lastPrefix, GM_ADDR output)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 68 * 1024);
    auto qLocal = buffer.GetWithOffset<float>(2048, 0);
    auto kLocal = buffer.GetWithOffset<float>(2048, 8192);
    auto prefixLocal = buffer.GetWithOffset<float>(2048, 16384);
    auto anchorLocal = buffer.GetWithOffset<float>(128, 24576);
    auto lastLocal = buffer.GetWithOffset<float>(128, 25088);
    KdaForward::Arch22::Chunk32::ScoreFactors16 factors{
        buffer.GetWithOffset<bfloat16_t>(2048, 25600),
        buffer.GetWithOffset<bfloat16_t>(2048, 29696),
        buffer.GetWithOffset<bfloat16_t>(2048, 33792),
        buffer.GetWithOffset<bfloat16_t>(2048, 37888),
        buffer.GetWithOffset<bfloat16_t>(2048, 41984),
        buffer.GetWithOffset<bfloat16_t>(2048, 46080),
    };
    auto exponent = buffer.GetWithOffset<float>(2048, 50176);
    auto product = buffer.GetWithOffset<float>(2048, 58368);
    AscendC::GlobalTensor<bfloat16_t> outGm;
    AscendC::GlobalTensor<float> qGm, kGm, prefixGm, anchorGm, lastGm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(q));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(k));
    prefixGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(prefix));
    anchorGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(anchor));
    lastGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(lastPrefix));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    AscendC::DataCopy(qLocal, qGm, 2048);
    AscendC::DataCopy(kLocal, kGm, 2048);
    AscendC::DataCopy(prefixLocal, prefixGm, 2048);
    AscendC::DataCopy(anchorLocal, anchorGm, 128);
    AscendC::DataCopy(lastLocal, lastGm, 128);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    KdaForward::Arch22::Chunk32::BuildCenteredScoreFactors16(
        qLocal, kLocal, prefixLocal, lastLocal, anchorLocal, factors,
        exponent, product, 0.08838834764831845F);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(outGm[0], factors.qScore, 2048);
    AscendC::DataCopy(outGm[2048], factors.kScorePlus, 2048);
    AscendC::DataCopy(outGm[4096], factors.kScoreMinus, 2048);
    AscendC::DataCopy(outGm[6144], factors.qPlus, 2048);
    AscendC::DataCopy(outGm[8192], factors.kPlus, 2048);
    AscendC::DataCopy(outGm[10240], factors.kResidual, 2048);
}
