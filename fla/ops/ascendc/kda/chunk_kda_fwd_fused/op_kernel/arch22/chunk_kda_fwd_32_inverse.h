// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "chunk_kda_fwd_32_layout.h"

namespace KdaForward::Arch22::Chunk32 {
// S2 candidate for one AIV. The caller supplies a full 32x32 FP32 matrix
// initialized to I and a column-major matrix containing -L (strict lower
// triangle; diagonal and upper entries are ignored). Scratch is one 32x8
// broadcast table plus one 32-element row copy. All four tensors must be
// physically disjoint and remain live until the caller drains PIPE_V.
//
// This uses the DAV_2201 Vector API pattern already used by Arch22 Prepare's
// LeafInverse32. The caller still owns score packing, beta mask, BF16 cast,
// GM handoff, and the single-owner READY protocol.
__aicore__ inline void InvertUnitLower32(
    AscendC::LocalTensor<float> inverse,
    AscendC::LocalTensor<float> negativeLowerByColumn,
    AscendC::LocalTensor<float> broadcast,
    AscendC::LocalTensor<float> rowCopy)
{
    for (uint32_t k = 0; k + 1 < Chunk; ++k) {
        // Brcb copies each of the 32 column coefficients to eight lanes;
        // the repeat strides below address one broadcast coefficient per row.
        AscendC::Brcb(broadcast, negativeLowerByColumn[k * Chunk], 4, {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(rowCopy, inverse[k * Chunk], 0.0F, Chunk);
        AscendC::PipeBarrier<PIPE_V>();
        const uint32_t first = k + 1;
        const uint32_t remaining = Chunk - first;
        AscendC::BinaryRepeatParams update{1, 1, 0, 4, 0, 1};
        AscendC::MulAddDst(inverse[first * Chunk], rowCopy,
                             broadcast[first * 8], Chunk, remaining, update);
        AscendC::PipeBarrier<PIPE_V>();
    }
}
} // namespace KdaForward::Arch22::Chunk32
