// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Vector-only local validation probe; production C32 remains one MIX launch.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_gate.h"

extern "C" __global__ __vector__ void chunk_kda_fwd_c32_gate_probe(
    GM_ADDR gateInput, GM_ADDR dtBiasInput, GM_ADDR aLogInput,
    GM_ADDR betaInput, GM_ADDR output)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 40 * 1024);
    auto gate = buffer.GetWithOffset<float>(4096, 0);
    auto scratch = buffer.GetWithOffset<float>(4096, 16384);
    auto bias = buffer.GetWithOffset<float>(128, 32768);
    auto aLog = buffer.GetWithOffset<float>(8, 33280);
    auto last = buffer.GetWithOffset<float>(128, 33312);
    auto anchor = buffer.GetWithOffset<float>(128, 33824);
    auto gamma = buffer.GetWithOffset<float>(128, 34336);
    auto beta = buffer.GetWithOffset<float>(32, 34848);
    auto betaScratch = buffer.GetWithOffset<float>(32, 34976);
    AscendC::GlobalTensor<float> gateGm, biasGm, aLogGm, betaGm, outGm;
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gateInput));
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dtBiasInput));
    aLogGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLogInput));
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(betaInput));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
    AscendC::DataCopy(gate, gateGm, 4096);
    AscendC::DataCopy(bias, biasGm, 128);
    AscendC::DataCopy(aLog, aLogGm, 8);
    AscendC::DataCopy(beta, betaGm, 32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    KdaForward::Arch22::Chunk32::ActivateSafeGatePrefix32(
        gate, bias, aLog, scratch, -5.0F, true);
    KdaForward::Arch22::Chunk32::BuildGateMetadata32(last, anchor, gamma, gate);
    KdaForward::Arch22::Chunk32::ActivateBeta32(beta, betaScratch);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(outGm, gate, 4096);
    AscendC::DataCopy(outGm[4096], last, 128);
    AscendC::DataCopy(outGm[4224], anchor, 128);
    AscendC::DataCopy(outGm[4352], gamma, 128);
    AscendC::DataCopy(outGm[4480], beta, 32);
}
