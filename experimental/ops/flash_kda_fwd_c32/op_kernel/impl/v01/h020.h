// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "h010.h"

namespace FLC32V01_KdaForward::FLC32V01_Arch22::FLC32V01_Chunk32 {
constexpr AscendC::FixpipeConfig ScoreNdOutput{AscendC::CO2Layout::ROW_MAJOR, false};

// S1 consumes the three centered BF16 factors produced by S0. The operands
// are 32x128 ND matrices in GM. Each output is a 32x32 FP32 ND matrix in GM.
// The 32x32 probe computes the whole matrix in one MMAD per score. S2 must
// zero the strict upper triangle before reading or gathering it. For gate=-5
// that unused region can overflow FP32; lower entries remain independent.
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
    AscendC::GlobalTensor<float> score
#if defined(FLC32V01_KDA_G4_TRACE)
    ,__gm__ uint32_t* firstFixMarker=nullptr,AscendC::TEventID firstFixEvent={}
#endif
    )
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    // The upper triangle is masked by S2 before any scalar or vector read.
    // For extreme negative gates its unused values may overflow FP32; each
    // output MAC is independent, so the finite lower triangle is unchanged.
    // One 32x32 MMAD per score removes four tiny MMAD/Fixpipe pairs and
    // repeatedly loading the same K blocks into L0A/B.
    AscendC::LoadData2DParams right{};
    right.repeatTimes = 1;
    right.srcStride = 1;
    for (uint32_t kBlock = 0; kBlock < KeyDim / 16; ++kBlock)
        for (uint32_t colBand = 0; colBand < Chunk / 16; ++colBand)
            AscendC::LoadData(
                l0b[kBlock * Chunk * 16 + colBand * 16 * 16],
                l1KScoreMinus[kBlock * Chunk * 16 + colBand * 16 * 16], right);
    for (uint32_t scoreKind = 0; scoreKind < 2; ++scoreKind) {
        auto left = scoreKind == 0 ? l1KScorePlus : l1QScore;
        for (uint32_t rowBand = 0; rowBand < Chunk / 16; ++rowBand)
            LoadScoreLeft16(l0a[rowBand * KeyDim * 16], left, rowBand);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
        AscendC::MmadParams mm{};
        mm.m = Chunk;
        mm.n = Chunk;
        mm.k = KeyDim;
        mm.cmatrixInitVal = true;
        AscendC::Mmad(l0c, l0a, l0b, mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        auto store = AscendC::FixpipeParamsV220(Chunk, Chunk, Chunk, Chunk, false);
        store.quantPre = QuantMode_t::NoQuant;
        AscendC::Fixpipe<float, float, ScoreNdOutput>(
            score[scoreKind * Chunk * Chunk], l0c, store);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
#if defined(FLC32V01_KDA_G4_TRACE)
        if(scoreKind==0 && firstFixMarker) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(firstFixEvent);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(firstFixEvent);
            AscendC::WriteGmBypassDCache<uint32_t>(firstFixMarker,1);
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
#endif
    }
}

} // namespace FLC32V01_KdaForward::FLC32V01_Arch22::FLC32V01_Chunk32
