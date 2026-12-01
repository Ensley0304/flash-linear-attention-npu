// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "chunk_kda_fwd_32_layout.h"

namespace KdaForward::Arch22::Chunk32 {
constexpr AscendC::FixpipeConfig ScoreNdOutput{AscendC::CO2Layout::ROW_MAJOR, false};

// S1 consumes the three centered BF16 factors produced by S0. The operands
// are 32x128 ND matrices in GM. Each output is a 32x32 FP32 ND matrix in GM.
// Only the two diagonal 16x16 tiles and the lower-left tile are computed.
// S2 must ignore the unwritten upper-right tile and the upper half of each
// diagonal tile. Avoiding the upper-right MMAD is required for gate=-5: its
// real-valued exponent can exceed the FP32 accumulation range.
__aicore__ inline void LoadScoreFactor32(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::GlobalTensor<bfloat16_t> src)
{
    AscendC::Nd2NzParams copy{};
    copy.ndNum = 1;
    copy.nValue = Chunk;
    copy.dValue = KeyDim;
    copy.srcDValue = KeyDim;
    copy.dstNzNStride = 1;
    copy.dstNzC0Stride = Chunk;
    AscendC::DataCopy(dst, src, copy);
}

__aicore__ inline void LoadScoreLeft16(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::LocalTensor<bfloat16_t> src,
    uint32_t rowBand)
{
    AscendC::LoadData2DParams copy{};
    copy.repeatTimes = KeyDim / 16;
    copy.srcStride = Chunk / 16;
    AscendC::LoadData(dst, src[rowBand * 16 * 16], copy);
}

__aicore__ inline void LoadScoreRight16(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::LocalTensor<bfloat16_t> src,
    uint32_t colBand)
{
    // The NZ fractal already has the source row in the B2 N direction.
    // Transposing the fractal would mix token rows with K channels.
    AscendC::LoadData2DParams copy{};
    copy.repeatTimes = 1;
    copy.srcStride = 1;
    for (uint32_t kBlock = 0; kBlock < KeyDim / 16; ++kBlock) {
        // Nd2Nz stores each K tile as two adjacent 16-row fractals.
        AscendC::LoadData(
            dst[kBlock * 16 * 16],
            src[kBlock * Chunk * 16 + colBand * 16 * 16], copy);
    }
}

// Caller owns L1/L0 lifetimes and starts the three GM->L1 copies before this
// call. l0c must
// remain free until its final Fixpipe completes. The serial event schedule is
// intentionally conservative; the complete fused kernel will pipeline it.
__aicore__ inline void ComputeScoreTriangular32(
    AscendC::LocalTensor<bfloat16_t> l1QScore,
    AscendC::LocalTensor<bfloat16_t> l1KScorePlus,
    AscendC::LocalTensor<bfloat16_t> l1KScoreMinus,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> l0c,
    AscendC::GlobalTensor<float> score)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    for (uint32_t scoreKind = 0; scoreKind < 2; ++scoreKind) {
        for (uint32_t rowBand = 0; rowBand < 2; ++rowBand) {
            for (uint32_t colBand = 0; colBand <= rowBand; ++colBand) {
                LoadScoreRight16(l0b, l1KScoreMinus, colBand);
                if (scoreKind == 0) {
                    LoadScoreLeft16(l0a, l1KScorePlus, rowBand);
                } else {
                    LoadScoreLeft16(l0a, l1QScore, rowBand);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
                AscendC::MmadParams mm{};
                mm.m = 16;
                mm.n = 16;
                mm.k = KeyDim;
                mm.cmatrixInitVal = true;
                AscendC::Mmad(l0c, l0a, l0b, mm);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
                auto store = AscendC::FixpipeParamsV220(16, 16, 16, Chunk, false);
                store.quantPre = QuantMode_t::NoQuant;
                uint32_t offset = scoreKind * Chunk * Chunk +
                    rowBand * 16 * Chunk + colBand * 16;
                AscendC::Fixpipe<float, float, ScoreNdOutput>(score[offset], l0c, store);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
                // The target probe observed stale operands without this full
                // fence when the next tile reused L0A/B/C. Replace it only
                // after validating a narrower event schedule on A3.
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

} // namespace KdaForward::Arch22::Chunk32
