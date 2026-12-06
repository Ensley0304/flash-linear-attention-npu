// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "h010.h"
#ifndef FLC32V11_KDA_C32_SOLVE_PACK_BATCH
#define FLC32V11_KDA_C32_SOLVE_PACK_BATCH false
#endif

namespace FLC32V11_KdaForward::FLC32V11_Arch22::FLC32V11_Chunk32 {

// S2's single AIV owner receives two 32x32 FP32 ND scores: B followed by
// Araw. S1 writes only three 16x16 tiles per score, so the upper-right tile
// is uninitialized. This routine never reads any score above the diagonal.
// It materializes -L in column-major order with one batched Gather, creates
// the identity without an external initialization launch, and casts M/A to
// BF16 only after the FP32 inverse is complete. The caller owns all DMA and
// the one-owner READY protocol; tensors must have disjoint physical storage.
__aicore__ inline void SolveScore32(
    AscendC::LocalTensor<float> score,
    AscendC::LocalTensor<float> beta,
    AscendC::LocalTensor<float> inverse,
    AscendC::LocalTensor<float> negativeLowerByColumn,
    AscendC::LocalTensor<float> coefficients,
    AscendC::LocalTensor<float> rowCopy,
    AscendC::LocalTensor<int32_t> baseIndex,
    AscendC::LocalTensor<int32_t> gatherIndex,
    AscendC::LocalTensor<float> gathered,
    AscendC::LocalTensor<float> negativeBeta,
    AscendC::LocalTensor<bfloat16_t> mOut,
    AscendC::LocalTensor<bfloat16_t> aOut)
{
    // S1's GM writes and both GM->UB reads must retire before scalar reads.
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Duplicate(inverse,0.0F,Chunk*Chunk);
    AscendC::Muls(negativeBeta,beta,-1.0F,Chunk);
    for (uint32_t row=0;row+1<Chunk;++row) {
        // Gather reads the entire first score matrix, so initialize its
        // unused strict upper triangle before the batched transfer.
        uint64_t upperMask[2]={0xffffffffULL & ~((uint64_t(1)<<(row+1))-1),0};
        if constexpr (FLC32V11_KDA_C32_SOLVE_PACK_BATCH) {
            // Same row mask in B and Araw, separated by 128 32-byte blocks.
            AscendC::Duplicate(score[row*Chunk],0.0F,upperMask,2,1,128);
        } else {
            AscendC::Duplicate(score[row*Chunk],0.0F,upperMask,1,1,1);
            AscendC::Duplicate(score[Chunk*Chunk+row*Chunk],0.0F,upperMask,1,1,1);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for (uint32_t row=0;row<Chunk;++row) {
        inverse.SetValue(row*Chunk+row,1.0F);
        // Gather consumes byte offsets. The 32 row bases are expanded into
        // one 32x32 column-major offset table below.
        baseIndex.SetValue(row,static_cast<int32_t>(row*Chunk*sizeof(float)));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    for (uint32_t col=0;col<Chunk;++col)
        AscendC::Adds(gatherIndex[col*Chunk],baseIndex,
                      static_cast<int32_t>(col*sizeof(float)),Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Gather(gathered,score,gatherIndex.ReinterpretCast<uint32_t>(),0,Chunk*Chunk);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (FLC32V11_KDA_C32_SOLVE_PACK_BATCH) {
        // Each repeat processes one contiguous column of the transposed B.
        // negativeBeta is shared; the FP32 multiply operands/order are unchanged.
        AscendC::Mul(negativeLowerByColumn,gathered,negativeBeta,Chunk,Chunk,
                     {1,1,1,4,4,0});
    } else {
        for (uint32_t col=0;col<Chunk;++col)
            AscendC::Mul(negativeLowerByColumn[col*Chunk],gathered[col*Chunk],negativeBeta,Chunk);
    }
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t col=0;col<Chunk;++col) {
        // A row r contributes only when r > col.
        uint64_t lowerMask[2]={((uint64_t(1)<<(col+1))-1),0};
        AscendC::Duplicate(negativeLowerByColumn[col*Chunk],0.0F,lowerMask,1,1,1);
    }
    AscendC::PipeBarrier<PIPE_V>();
    // Brcb uses four repeats per 32-element column and 31 columns fit the
    // uint8 repeat budget. Its output is 31 disjoint 32x8 coefficient blocks.
    AscendC::Brcb(coefficients,negativeLowerByColumn,4*(Chunk-1),{1,8});
    AscendC::PipeBarrier<PIPE_V>();
    InvertUnitLower32(inverse, negativeLowerByColumn, coefficients, rowCopy);
    AscendC::Cast(mOut, inverse, AscendC::RoundMode::CAST_RINT, Chunk * Chunk);
    AscendC::Cast(aOut, score[Chunk * Chunk], AscendC::RoundMode::CAST_RINT,
                  Chunk * Chunk);
    AscendC::PipeBarrier<PIPE_V>();
}

} // namespace FLC32V11_KdaForward::FLC32V11_Arch22::FLC32V11_Chunk32
