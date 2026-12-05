// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "chunk_kda_fwd_32_layout.h"

namespace KdaForward::Arch22::Chunk32 {
// S0 safe-gate activation and one complete 32-row prefix for one value head.
// Each AIV may independently call this on its own full gate copy. The caller
// loads rawGate[32,128], dtBias[128], aLog[8] and owns the metadata lifetime.
// Output stays in natural-log units for BuildCenteredScoreFactors16; only its
// own 16-row half and row 31 need remain live during factor construction.
// Gate and scratch are disjoint 16 KiB FP32 buffers. aLog is 32B aligned.
__aicore__ inline void ActivateSafeGatePrefix32(
    AscendC::LocalTensor<float> gate,
    AscendC::LocalTensor<float> dtBias,
    AscendC::LocalTensor<float> aLog,
    AscendC::LocalTensor<float> scratch,
    float lowerBound,
    bool hasDtBias)
{
    constexpr uint32_t count = Chunk * KeyDim;
    AscendC::Exp(aLog, aLog, 1);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    const float eig = aLog.GetValue(0);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    if (hasDtBias) {
        for (uint32_t row = 0; row < Chunk; ++row) {
            AscendC::Add(gate[row * KeyDim], gate[row * KeyDim], dtBias, KeyDim);
        }
        KDA_VS;
    }
    AscendC::Muls(scratch, gate, -eig, count);
    KDA_VS;
    AscendC::Exp(scratch, scratch, count);
    KDA_VS;
    AscendC::Adds(scratch, scratch, 1.0F, count);
    KDA_VS;
    AscendC::Duplicate(gate, lowerBound, count);
    KDA_VS;
    AscendC::Div(gate, gate, scratch, count);
    KDA_VS;
    for (uint32_t row = 1; row < Chunk; ++row) {
        AscendC::Add(gate[row * KeyDim], gate[row * KeyDim],
                     gate[(row - 1) * KeyDim], KeyDim);
        KDA_VS;
    }
}

__aicore__ inline void BuildGateMetadata32(
    AscendC::LocalTensor<float> lastPrefix,
    AscendC::LocalTensor<float> anchor,
    AscendC::LocalTensor<float> gamma,
    AscendC::LocalTensor<float> fullPrefix)
{
    AscendC::Adds(lastPrefix, fullPrefix[(Chunk - 1) * KeyDim], 0.0F, KeyDim);
    KDA_VS;
    AscendC::Muls(anchor, lastPrefix, 0.5F, KeyDim);
    AscendC::Exp(gamma, lastPrefix, KeyDim);
    KDA_VS;
}

// S0 beta metadata: sigmoid(rawBeta) in FP32, shared by the S2 and S4
// consumers. The caller keeps the result live through both consumers.
__aicore__ inline void ActivateBeta32(
    AscendC::LocalTensor<float> beta,
    AscendC::LocalTensor<float> scratch)
{
    AscendC::Muls(scratch, beta, -1.0F, Chunk);
    KDA_VS;
    AscendC::Exp(scratch, scratch, Chunk);
    KDA_VS;
    AscendC::Adds(scratch, scratch, 1.0F, Chunk);
    KDA_VS;
    AscendC::Duplicate(beta, 1.0F, Chunk);
    KDA_VS;
    AscendC::Div(beta, beta, scratch, Chunk);
    KDA_VS;
}
} // namespace KdaForward::Arch22::Chunk32
