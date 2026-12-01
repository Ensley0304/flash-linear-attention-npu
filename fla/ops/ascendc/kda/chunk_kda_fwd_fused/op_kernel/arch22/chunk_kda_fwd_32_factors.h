// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "chunk_kda_fwd_32_layout.h"

namespace KdaForward::Arch22::Chunk32 {
// S0's factor construction for one AIV's 16 consecutive rows. q and k have
// already passed the operator's normalization in FP32; prefix is the cumulative gate
// in natural-log units. lastPrefix is row 31 and anchor=lastPrefix/2, both
// replicated in this AIV's UB. The caller owns input loading, normalization,
// gate activation/cumsum, beta/gamma, and the GM handoff.
struct ScoreFactors16 {
    AscendC::LocalTensor<bfloat16_t> qScore;
    AscendC::LocalTensor<bfloat16_t> kScorePlus;
    AscendC::LocalTensor<bfloat16_t> kScoreMinus;
    AscendC::LocalTensor<bfloat16_t> qPlus;
    AscendC::LocalTensor<bfloat16_t> kPlus;
    AscendC::LocalTensor<bfloat16_t> kResidual;
};

// The two FP32 scratch tensors each contain 16x128 elements. Every call to
// Exp sees an exponent in [-80,80] when gate increments are in [-5,0] and
// the chunk contains 32 tokens. All sources/destinations must be disjoint.
__aicore__ inline void BuildCenteredScoreFactors16(
    const AscendC::LocalTensor<float> q,
    const AscendC::LocalTensor<float> k,
    const AscendC::LocalTensor<float> prefix,
    const AscendC::LocalTensor<float> lastPrefix,
    const AscendC::LocalTensor<float> anchor,
    const ScoreFactors16 &out,
    const AscendC::LocalTensor<float> exponent,
    const AscendC::LocalTensor<float> product,
    float scale)
{
    constexpr uint32_t rows = Chunk / 2;
    constexpr uint32_t elems = rows * KeyDim;
    for (uint32_t row = 0; row < rows; ++row) {
        AscendC::Sub(exponent[row * KeyDim], prefix[row * KeyDim], anchor, KeyDim);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, q, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(product, product, scale, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.qScore, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Adds(exponent, prefix, 0.0F, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, q, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(product, product, scale, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.qPlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t row = 0; row < rows; ++row) {
        AscendC::Sub(exponent[row * KeyDim], prefix[row * KeyDim], anchor, KeyDim);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kScorePlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t row = 0; row < rows; ++row) {
        AscendC::Sub(exponent[row * KeyDim], anchor, prefix[row * KeyDim], KeyDim);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kScoreMinus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Adds(exponent, prefix, 0.0F, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kPlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t row = 0; row < rows; ++row) {
        AscendC::Sub(exponent[row * KeyDim], lastPrefix, prefix[row * KeyDim], KeyDim);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kResidual, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
}
} // namespace KdaForward::Arch22::Chunk32
