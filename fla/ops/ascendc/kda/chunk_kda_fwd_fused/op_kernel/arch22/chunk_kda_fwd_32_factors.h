// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "chunk_kda_fwd_32_layout.h"
#ifndef KDA_C32_FACTOR_SUB_BATCH
#define KDA_C32_FACTOR_SUB_BATCH false
#endif

namespace KdaForward::Arch22::Chunk32 {
// Diagnostic only: swaps the factor-building Exp for a multiply so the Exp cost
// can be isolated. Results are wrong by construction, never a candidate.
#if defined(KDA_C32_ABLATE_FACTOR_EXP)
#define KDA_FACTOR_EXP(dst, src, count) AscendC::Muls(dst, src, 1.0F, count)
#else
#define KDA_FACTOR_EXP(dst, src, count) AscendC::Exp(dst, src, count)
#endif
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

template<bool Reverse> __aicore__ inline void RowVectorSub16(
    const AscendC::LocalTensor<float> dst,
    const AscendC::LocalTensor<float> matrix,
    const AscendC::LocalTensor<float> vector)
{
    if constexpr (KDA_C32_FACTOR_SUB_BATCH) {
        AscendC::BinaryRepeatParams p{1,1,1,16,
            static_cast<uint8_t>(Reverse ? 0 : 16),
            static_cast<uint8_t>(Reverse ? 16 : 0)};
        if constexpr (Reverse) {
            AscendC::Sub(dst,vector,matrix,64,16,p);
            AscendC::Sub(dst[64],vector[64],matrix[64],64,16,p);
        } else {
            AscendC::Sub(dst,matrix,vector,64,16,p);
            AscendC::Sub(dst[64],matrix[64],vector[64],64,16,p);
        }
    } else {
        for(uint32_t row=0;row<16;++row) {
            if constexpr (Reverse) AscendC::Sub(dst[row*KeyDim],vector,matrix[row*KeyDim],KeyDim);
            else AscendC::Sub(dst[row*KeyDim],matrix[row*KeyDim],vector,KeyDim);
        }
    }
}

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
    RowVectorSub16<false>(exponent,prefix,anchor);
    AscendC::PipeBarrier<PIPE_V>();
    KDA_FACTOR_EXP(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, q, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(product, product, scale, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.qScore, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
    // kScorePlus uses the same centered exponent as qScore. Keep exponent
    // live until both FP32 products have been rounded to BF16.
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kScorePlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Adds(exponent, prefix, 0.0F, elems);
    AscendC::PipeBarrier<PIPE_V>();
    KDA_FACTOR_EXP(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, q, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(product, product, scale, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.qPlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
    // kPlus uses the same uncentered exponent as qPlus.
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kPlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();

    RowVectorSub16<true>(exponent,prefix,anchor);
    AscendC::PipeBarrier<PIPE_V>();
    KDA_FACTOR_EXP(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kScoreMinus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();

    RowVectorSub16<true>(exponent,prefix,lastPrefix);
    AscendC::PipeBarrier<PIPE_V>();
    KDA_FACTOR_EXP(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kResidual, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
}

// Experimental P/C path: publish the three S1 operands before generating
// projection factors. The established RunFixed path keeps the function above.
__aicore__ inline void BuildScoreOperandsFirst16(
    const AscendC::LocalTensor<float> q,
    const AscendC::LocalTensor<float> k,
    const AscendC::LocalTensor<float> prefix,
    const AscendC::LocalTensor<float> anchor,
    const ScoreFactors16 &out,
    const AscendC::LocalTensor<float> exponent,
    const AscendC::LocalTensor<float> product,
    float scale)
{
    constexpr uint32_t elems = (Chunk / 2) * KeyDim;
    RowVectorSub16<false>(exponent,prefix,anchor);
    AscendC::PipeBarrier<PIPE_V>();
    KDA_FACTOR_EXP(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, q, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(product, product, scale, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.qScore, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kScorePlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
    RowVectorSub16<true>(exponent,prefix,anchor);
    AscendC::PipeBarrier<PIPE_V>();
    KDA_FACTOR_EXP(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kScoreMinus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void BuildProjectionOperandsAfterScore16(
    const AscendC::LocalTensor<float> q,
    const AscendC::LocalTensor<float> k,
    const AscendC::LocalTensor<float> prefix,
    const AscendC::LocalTensor<float> lastPrefix,
    const ScoreFactors16 &out,
    const AscendC::LocalTensor<float> exponent,
    const AscendC::LocalTensor<float> product,
    float scale)
{
    constexpr uint32_t elems = (Chunk / 2) * KeyDim;
    AscendC::Adds(exponent, prefix, 0.0F, elems);
    AscendC::PipeBarrier<PIPE_V>();
    KDA_FACTOR_EXP(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, q, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(product, product, scale, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.qPlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kPlus, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
    RowVectorSub16<true>(exponent,prefix,lastPrefix);
    AscendC::PipeBarrier<PIPE_V>();
    KDA_FACTOR_EXP(exponent, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, k, exponent, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out.kResidual, product, AscendC::RoundMode::CAST_RINT, elems);
    AscendC::PipeBarrier<PIPE_V>();
}
} // namespace KdaForward::Arch22::Chunk32
