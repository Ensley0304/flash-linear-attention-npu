// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "h011.h"

namespace FLC32V03_KdaForward::FLC32V03_Arch22::FLC32V03_Chunk32 {
// S0 one-AIV half: normalize 16 BF16 rows of width 128 into FP32. Keep the
// FP32 result until BuildCenteredScoreFactors16 casts its final factors.
// This follows FLC32V03_Arch22 Prepare's pairwise 128->64 sum and WholeReduceSum API
// pattern, but deliberately omits its intermediate BF16 cast.
// Raw, normalized, squares, rstd, ones, and blocks must not overlap.
__aicore__ inline void NormalizeQkRows16(
    AscendC::LocalTensor<float> normalized,
    AscendC::LocalTensor<bfloat16_t> raw,
    AscendC::LocalTensor<float> squares,
    AscendC::LocalTensor<float> rstd,
    AscendC::LocalTensor<float> ones,
    AscendC::LocalTensor<float> blocks,
    float epsilon)
{
    constexpr uint32_t rows = Chunk / 2;
    constexpr uint32_t elems = rows * KeyDim;
    AscendC::Cast(normalized, raw, AscendC::RoundMode::CAST_NONE, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(squares, normalized, normalized, elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BinaryRepeatParams pairs{1, 1, 1, 16, 16, 16};
    AscendC::Add(squares, squares, squares[64], 64, rows, pairs);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(rstd, squares, 64, rows, 1, 1, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(rstd, rstd, epsilon, rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sqrt(rstd, rstd, rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(ones, 1.0F, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(rstd, ones, rstd, rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(blocks, rstd, 2, {1, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BinaryRepeatParams scale{1, 1, 0, 16, 16, 1};
    AscendC::Mul(normalized, normalized, blocks, 64, rows, scale);
    AscendC::Mul(normalized[64], normalized[64], blocks, 64, rows, scale);
    AscendC::PipeBarrier<PIPE_V>();
}

// Q then K, sixteen rows each, in adjacent raw/output ranges. Every row
// retains the exact 128->64 pairwise tree and existing scalar operations.
__aicore__ inline void NormalizeQkRows32(
    AscendC::LocalTensor<float> normalized,
    AscendC::LocalTensor<bfloat16_t> raw,
    AscendC::LocalTensor<float> squares,
    AscendC::LocalTensor<float> rstd,
    AscendC::LocalTensor<float> ones,
    AscendC::LocalTensor<float> blocks,
    float epsilon)
{
    constexpr uint32_t rows=32,elems=rows*KeyDim;
    AscendC::Cast(normalized,raw,AscendC::RoundMode::CAST_NONE,elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(squares,normalized,normalized,elems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BinaryRepeatParams pairs{1,1,1,16,16,16};
    AscendC::Add(squares,squares,squares[64],64,rows,pairs);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(rstd,squares,64,rows,1,1,16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(rstd,rstd,epsilon,rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sqrt(rstd,rstd,rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(ones,1.0F,64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(rstd,ones,rstd,rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(blocks,rstd,4,{1,8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BinaryRepeatParams scale{1,1,0,16,16,1};
    AscendC::Mul(normalized,normalized,blocks,64,rows,scale);
    AscendC::Mul(normalized[64],normalized[64],blocks,64,rows,scale);
    AscendC::PipeBarrier<PIPE_V>();
}
} // namespace FLC32V03_KdaForward::FLC32V03_Arch22::FLC32V03_Chunk32
