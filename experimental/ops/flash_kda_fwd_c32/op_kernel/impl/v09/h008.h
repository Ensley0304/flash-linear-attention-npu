// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "h010.h"
#ifndef FLC32V09_KDA_C32_GATE_INPUT_BATCH
#define FLC32V09_KDA_C32_GATE_INPUT_BATCH false
#endif
#ifndef FLC32V09_KDA_C32_GATE_PREFIX_REPEAT_SCAN
#define FLC32V09_KDA_C32_GATE_PREFIX_REPEAT_SCAN false
#endif

namespace FLC32V09_KdaForward::FLC32V09_Arch22::FLC32V09_Chunk32 {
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
        if constexpr(FLC32V09_KDA_C32_GATE_INPUT_BATCH) {
            AscendC::Add(gate,gate,dtBias,64,Chunk,{1,1,1,16,16,0});
            AscendC::Add(gate[64],gate[64],dtBias[64],64,Chunk,{1,1,1,16,16,0});
        } else {
        for (uint32_t row = 0; row < Chunk; ++row) {
            AscendC::Add(gate[row * KeyDim], gate[row * KeyDim], dtBias, KeyDim);
        }
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::Muls(scratch, gate, -eig, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(scratch, scratch, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(scratch, scratch, 1.0F, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(gate, lowerBound, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(gate, gate, scratch, count);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr(FLC32V09_KDA_C32_GATE_PREFIX_REPEAT_SCAN) {
        // Separate complete source/destination buffers at every level.
        // Each repeat covers 64 contiguous FP32 values (one half row).
        for(uint32_t level=0;level<5;++level) {
            const uint32_t step=1U<<level;
            auto src=(level&1U)?scratch:gate;
            auto dst=(level&1U)?gate:scratch;
            AscendC::Copy(dst.ReinterpretCast<uint32_t>(),src.ReinterpretCast<uint32_t>(),uint64_t(64),uint8_t(2*step),{1,1,8,8});
            AscendC::Add(dst[step*KeyDim],src[step*KeyDim],src,uint64_t(64),uint8_t(2*(Chunk-step)),{1,1,1,8,8,8});
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Copy(gate.ReinterpretCast<uint32_t>(),scratch.ReinterpretCast<uint32_t>(),uint64_t(64),uint8_t(64),{1,1,8,8});
        AscendC::PipeBarrier<PIPE_V>();
    } else for (uint32_t row = 1; row < Chunk; ++row) {
        AscendC::Add(gate[row * KeyDim], gate[row * KeyDim],
                     gate[(row - 1) * KeyDim], KeyDim);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void BuildGateMetadata32(
    AscendC::LocalTensor<float> lastPrefix,
    AscendC::LocalTensor<float> anchor,
    AscendC::LocalTensor<float> gamma,
    AscendC::LocalTensor<float> fullPrefix)
{
    AscendC::Adds(lastPrefix, fullPrefix[(Chunk - 1) * KeyDim], 0.0F, KeyDim);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(anchor, lastPrefix, 0.5F, KeyDim);
    AscendC::Exp(gamma, lastPrefix, KeyDim);
    AscendC::PipeBarrier<PIPE_V>();
}

// S0 beta metadata: sigmoid(rawBeta) in FP32, shared by the S2 and S4
// consumers. The caller keeps the result live through both consumers.
__aicore__ inline void ActivateBeta32(
    AscendC::LocalTensor<float> beta,
    AscendC::LocalTensor<float> scratch)
{
    AscendC::Muls(scratch, beta, -1.0F, Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(scratch, scratch, Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(scratch, scratch, 1.0F, Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(beta, 1.0F, Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(beta, beta, scratch, Chunk);
    AscendC::PipeBarrier<PIPE_V>();
}
} // namespace FLC32V09_KdaForward::FLC32V09_Arch22::FLC32V09_Chunk32
