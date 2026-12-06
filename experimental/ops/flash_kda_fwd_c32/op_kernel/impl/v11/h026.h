// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "h011.h"

namespace FLC32V11_KdaForward::FLC32V11_Arch22::FLC32V11_Chunk32 {

// S4, one AIV's 16 consecutive tokens. Beta remains FP32 through the
// correction, and Ccorr is rounded to BF16 only at the GM/L1 handoff.
// Inputs/output and scratch must occupy disjoint UB addresses.
template <uint32_t Columns = ValueDim>
__aicore__ inline void CorrectValues16(
    AscendC::LocalTensor<bfloat16_t> values,
    AscendC::LocalTensor<float> d,
    AscendC::LocalTensor<float> beta,
    AscendC::LocalTensor<float> work,
    AscendC::LocalTensor<bfloat16_t> corrected)
{
    constexpr uint32_t count = (Chunk / 2) * Columns;
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Cast(work, values, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(work, work, d, count);
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < Chunk / 2; ++row) {
        const float weight = beta.GetValue(row);
        AscendC::Muls(work[row * Columns], work[row * Columns],
                      weight, Columns);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(corrected, work, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
}

// Quartet V64 consumer: broadcast all 16 FP32 beta scalars once, then
// multiply their 64-column rows in one strided Vector instruction. The
// correction still rounds to BF16 at the original Ccorr handoff.
__aicore__ inline void CorrectValues16Batch64(
    AscendC::LocalTensor<bfloat16_t> values,
    AscendC::LocalTensor<float> d,
    AscendC::LocalTensor<float> beta,
    AscendC::LocalTensor<float> work,
    AscendC::LocalTensor<float> rowScale,
    AscendC::LocalTensor<bfloat16_t> corrected)
{
    constexpr uint32_t count = (Chunk / 2) * 64;
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Cast(work, values, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(work, work, d, count);
    AscendC::Brcb(rowScale, beta, (Chunk / 2) / 8, {1, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(work, work, rowScale, 64, Chunk / 2,
                 {1, 1, 0, 8, 8, 1});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(corrected, work, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
}

// Full V128 consumer: one beta broadcast, then two disjoint 64-column
// strided multiplies. The FP32 correction and BF16 handoff are unchanged.
__aicore__ inline void CorrectValues16Batch128(
    AscendC::LocalTensor<bfloat16_t> values,
    AscendC::LocalTensor<float> d,
    AscendC::LocalTensor<float> beta,
    AscendC::LocalTensor<float> work,
    AscendC::LocalTensor<float> rowScale,
    AscendC::LocalTensor<bfloat16_t> corrected)
{
    constexpr uint32_t count = (Chunk / 2) * ValueDim;
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Cast(work, values, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(work, work, d, count);
    AscendC::Brcb(rowScale, beta, (Chunk / 2) / 8, {1, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(work, work, rowScale, 64, Chunk / 2,
                 {1, 1, 0, 16, 16, 1});
    AscendC::Mul(work[64], work[64], rowScale, 64, Chunk / 2,
                 {1, 1, 0, 16, 16, 1});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(corrected, work, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
}

// Independent old-state scaling; metadata and prior state must already be ready.
// No Delta wait here. Keep Cast -> Mul and Add -> BF16 as distinct instructions.
template <uint32_t Columns = ValueDim>
__aicore__ inline void PrepareScaledState64(
    AscendC::LocalTensor<bfloat16_t> oldState, AscendC::LocalTensor<float> gamma,
    AscendC::LocalTensor<float> work, AscendC::LocalTensor<float> rowScale)
{
    constexpr uint32_t rows=KeyDim/2, count=rows*Columns;
    // Brcb makes one 32-byte block per row. The two strided Mul calls cover
    // columns 0..63 and 64..127 without 64 scalar reads or row-sized V calls.
    AscendC::Brcb(rowScale, gamma, rows / 8, {1, 8});
    AscendC::Cast(work, oldState, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (Columns == 64) {
        AscendC::Mul(work, work, rowScale, 64, rows,
                     {1, 1, 0, 8, 8, 1});
    } else {
        static_assert(Columns == 128);
        AscendC::Mul(work, work, rowScale, 64, rows,
                     {1, 1, 0, 16, 16, 1});
        AscendC::Mul(work[64], work[64], rowScale, 64, rows,
                     {1, 1, 0, 16, 16, 1});
    }
    AscendC::PipeBarrier<PIPE_V>();
}
template <uint32_t Columns = ValueDim>
__aicore__ inline void FinishState64(
    AscendC::LocalTensor<float> delta,AscendC::LocalTensor<float> work,
    AscendC::LocalTensor<bfloat16_t> newState)
{
    constexpr uint32_t count=(KeyDim/2)*Columns;
    AscendC::Add(work,work,delta,count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(newState, work, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
}

// S7, one AIV's 64 consecutive key channels. oldState/newState are BF16
// 64x128 double-buffer slots. Delta is kept FP32 until the final state cast.
// The caller performs the complete Delta handoff before this call and only
// publishes newState after its V->MTE3 transfer has retired.
template <uint32_t Columns = ValueDim>
__aicore__ inline void UpdateState64(
    AscendC::LocalTensor<bfloat16_t> oldState,
    AscendC::LocalTensor<float> delta,
    AscendC::LocalTensor<float> gamma,
    AscendC::LocalTensor<float> work,
    AscendC::LocalTensor<float> rowScale,
    AscendC::LocalTensor<bfloat16_t> newState)
{
    constexpr uint32_t rows = KeyDim / 2;
    constexpr uint32_t count = rows * Columns;
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    // Brcb makes one 32-byte block per row. The two strided Mul calls cover
    // columns 0..63 and 64..127 without 64 scalar reads or row-sized V calls.
    AscendC::Brcb(rowScale, gamma, rows / 8, {1, 8});
    AscendC::Cast(work, oldState, AscendC::RoundMode::CAST_NONE, count);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (Columns == 64) {
        AscendC::Mul(work, work, rowScale, 64, rows,
                     {1, 1, 0, 8, 8, 1});
    } else {
        static_assert(Columns == 128);
        AscendC::Mul(work, work, rowScale, 64, rows,
                     {1, 1, 0, 16, 16, 1});
        AscendC::Mul(work[64], work[64], rowScale, 64, rows,
                     {1, 1, 0, 16, 16, 1});
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(work,work,delta,count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(newState, work, AscendC::RoundMode::CAST_RINT, count);
    AscendC::PipeBarrier<PIPE_V>();
}

} // namespace FLC32V11_KdaForward::FLC32V11_Arch22::FLC32V11_Chunk32
