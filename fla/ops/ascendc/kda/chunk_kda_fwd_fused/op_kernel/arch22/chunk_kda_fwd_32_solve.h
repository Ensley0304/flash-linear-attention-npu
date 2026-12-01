// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "chunk_kda_fwd_32_inverse.h"

namespace KdaForward::Arch22::Chunk32 {

// S2's single AIV owner receives two 32x32 FP32 ND scores: B followed by
// Araw. S1 writes only three 16x16 tiles per score, so the upper-right tile
// is uninitialized. This routine never reads any score above the diagonal.
// It materializes -L in column-major order for InvertUnitLower32, creates
// the identity without an external initialization launch, and casts M/A to
// BF16 only after the FP32 inverse is complete. The caller owns all DMA and
// the one-owner READY protocol; tensors must have disjoint physical storage.
__aicore__ inline void SolveScore32(
    AscendC::LocalTensor<float> score,
    AscendC::LocalTensor<float> beta,
    AscendC::LocalTensor<float> inverse,
    AscendC::LocalTensor<float> negativeLowerByColumn,
    AscendC::LocalTensor<float> broadcast,
    AscendC::LocalTensor<float> rowCopy,
    AscendC::LocalTensor<bfloat16_t> mOut,
    AscendC::LocalTensor<bfloat16_t> aOut)
{
    // S1's GM writes and both GM->UB reads must retire before scalar reads.
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    for (uint32_t row = 0; row < Chunk; ++row) {
        const float betaRow = beta.GetValue(row);
        for (uint32_t col = 0; col < Chunk; ++col) {
            inverse.SetValue(row * Chunk + col, row == col ? 1.0F : 0.0F);
            const float lower = col < row ? score.GetValue(row * Chunk + col) : 0.0F;
            negativeLowerByColumn.SetValue(col * Chunk + row, -betaRow * lower);
            if (col > row) {
                score.SetValue(Chunk * Chunk + row * Chunk + col, 0.0F);
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    InvertUnitLower32(inverse, negativeLowerByColumn, broadcast, rowCopy);
    AscendC::Cast(mOut, inverse, AscendC::RoundMode::CAST_RINT, Chunk * Chunk);
    AscendC::Cast(aOut, score[Chunk * Chunk], AscendC::RoundMode::CAST_RINT,
                  Chunk * Chunk);
    AscendC::PipeBarrier<PIPE_V>();
}

} // namespace KdaForward::Arch22::Chunk32
