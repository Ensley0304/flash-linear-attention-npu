// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "h011.h"

namespace FLC32V10_KdaForward::FLC32V10_Arch22::FLC32V10_Chunk32 {
// S2 candidate for one AIV. The caller supplies a full 32x32 FP32 matrix
// initialized to I and a column-major matrix containing -L (strict lower
// triangle; diagonal and upper entries are ignored). Scratch is one 32x8
// table of all 31 broadcast columns. Each update reads row k directly from
// inverse and writes only rows greater than k, so the source and destination
// ranges are disjoint. The caller retains the unused row-copy slot for now.
//
// This uses the DAV_2201 Vector API pattern already used by FLC32V10_Arch22 Prepare's
// LeafInverse32. The caller still owns score packing, beta mask, BF16 cast,
// GM handoff, and the single-owner READY protocol.
__aicore__ inline void InvertUnitLower32(
    AscendC::LocalTensor<float> inverse,
    AscendC::LocalTensor<float> negativeLowerByColumn,
    AscendC::LocalTensor<float> coefficients,
    AscendC::LocalTensor<float> rowCopy)
{
    for (uint32_t k = 0; k + 1 < Chunk; ++k) {
        // All 31 columns were broadcast before the dependency chain. This
        // avoids a Brcb and a Vector barrier for each inverse step.
        const uint32_t first = k + 1;
        const uint32_t remaining = Chunk - first;
        AscendC::BinaryRepeatParams update{1, 1, 0, 4, 0, 1};
        AscendC::MulAddDst(inverse[first * Chunk], inverse[k * Chunk],
                             coefficients[k * Chunk * 8 + first * 8], Chunk, remaining, update);
        AscendC::PipeBarrier<PIPE_V>();
    }
}
} // namespace FLC32V10_KdaForward::FLC32V10_Arch22::FLC32V10_Chunk32
