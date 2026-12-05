// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "chunk_kda_fwd_32_layout.h"
#include "chunk_kda_fwd_32_bulk_copy.h"

namespace KdaForward::Arch22::Chunk32 {
constexpr AscendC::FixpipeConfig ProjectNdOutput{AscendC::CO2Layout::ROW_MAJOR, false};

// Input ND matrices are loaded into their own NZ regions of L1. The caller
// keeps them live until every Cube consumer has finished reading L0A/B.
template <uint32_t Columns = KeyDim>
__aicore__ inline void LoadProjectFactor32(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::GlobalTensor<bfloat16_t> src)
{
    AscendC::Nd2NzParams copy{};
    copy.ndNum = 1;
    copy.nValue = Chunk;
    copy.dValue = Columns;
    copy.srcDValue = Columns;
    copy.dstNzNStride = 1;
    copy.dstNzC0Stride = Chunk;
    AscendC::DataCopy(dst, src, copy);
}

template <uint32_t Columns = ValueDim>
__aicore__ inline void LoadProjectState128(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::GlobalTensor<bfloat16_t> src)
{
    AscendC::Nd2NzParams copy{};
    copy.ndNum = 1;
    copy.nValue = KeyDim;
    copy.dValue = Columns;
    copy.srcDValue = Columns;
    copy.dstNzNStride = 1;
    copy.dstNzC0Stride = KeyDim;
    AscendC::DataCopy(dst, src, copy);
}

__aicore__ inline void LoadProjectLeft16x128(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::LocalTensor<bfloat16_t> src,
    uint32_t rowBand)
{
    AscendC::LoadData2DParams load{};
    load.repeatTimes = KeyDim / 16;
    load.srcStride = Chunk / 16;
    AscendC::LoadData(dst, src[rowBand * 16 * 16], load);
}

__aicore__ inline void LoadProjectRight128x16(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::LocalTensor<bfloat16_t> src,
    uint32_t colBand)
{
    // H arrives in KxV row-major order. Its NZ tile is K-rows x V-cols,
    // whereas B2 needs V-rows x K-cols. Transpose each 16x16 fractal.
    AscendC::LoadData2dTransposeParams load{};
    load.repeatTimes = KeyDim / 16;
    load.srcStride = 1;
    AscendC::LoadDataWithTranspose(dst, src[colBand * KeyDim * 16], load);
}

// S3 projects Kplus@H to FP32 D in GM. S8a projects Qplus@H into a
// dedicated 16 KiB L0C bank and leaves it there until S8b. Both issue one
// full 32x128 MMAD; KeepL0C determines whether Fixpipe runs.
template <bool KeepL0C, uint32_t Columns = ValueDim, bool BulkCopy = false, typename DType = float>
__aicore__ inline void ProjectState32(
    AscendC::LocalTensor<bfloat16_t> leftL1,
    AscendC::LocalTensor<bfloat16_t> stateL1,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> l0c,
    AscendC::GlobalTensor<DType> dOut)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    // Both S3 and S8a issue one full-size MMAD. E stays in the same NZ
    // ordering as S8b's full-size accumulation.
    if constexpr (BulkCopy) {
        BulkLeft<Chunk,KeyDim>(l0a,leftL1);
        BulkRight<KeyDim,Columns>(l0b,stateL1);
    } else {
    AscendC::LoadData2DParams left{};
    left.repeatTimes=1;
    for(uint32_t rowBand=0;rowBand<Chunk/16;++rowBand)
        for(uint32_t kBand=0;kBand<KeyDim/16;++kBand)
            AscendC::LoadData(
                l0a[rowBand*KeyDim*16+kBand*16*16],
                leftL1[kBand*Chunk*16+rowBand*16*16],left);
    AscendC::LoadData2dTransposeParams right{};
    right.repeatTimes=1;
    right.srcStride=1;
    for(uint32_t colBand=0;colBand<Columns/16;++colBand)
        for(uint32_t kBand=0;kBand<KeyDim/16;++kBand)
            AscendC::LoadDataWithTranspose(
                l0b[kBand*Columns*16+colBand*16*16],
                stateL1[colBand*KeyDim*16+kBand*16*16],right);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::MmadParams mm{};
    mm.m=Chunk;mm.n=Columns;mm.k=KeyDim;mm.cmatrixInitVal=true;
    AscendC::Mmad(l0c,l0a,l0b,mm);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    if constexpr (!KeepL0C) {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        // FixpipeParamsV220 takes N, M, source M stride, destination D.
        auto store=AscendC::FixpipeParamsV220(
            Columns,Chunk,Chunk,Columns,false);
        store.quantPre=sizeof(DType)==2 ? QuantMode_t::F322BF16 : QuantMode_t::NoQuant;
        AscendC::Fixpipe<DType,float,ProjectNdOutput>(dOut,l0c,store);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// State-lag variant of S3/S8a. The state operand arrives in two separately rounded
// BF16 pieces: StateScaled = BF16(gamma*H_prev) and DeltaBf16 = BF16(Delta_prev), so
//     left @ H(j) == left @ StateScaled + left @ DeltaBf16
// The left operand is identical for both terms, so L0A is loaded once and only L0B is
// refilled after the first MMAD has consumed it. One Fixpipe as before.
template <bool KeepL0C, uint32_t Columns = ValueDim, bool BulkCopy = false, typename DType = float>
__aicore__ inline void ProjectState32TwoTerm(
    AscendC::LocalTensor<bfloat16_t> leftL1,
    AscendC::LocalTensor<bfloat16_t> stateL1,
    AscendC::LocalTensor<bfloat16_t> deltaL1,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> l0c,
    AscendC::GlobalTensor<DType> dOut)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    if constexpr (BulkCopy) {
        BulkLeft<Chunk,KeyDim>(l0a,leftL1);
        BulkRight<KeyDim,Columns>(l0b,stateL1);
    } else {
        AscendC::LoadData2DParams left{};
        left.repeatTimes=1;
        for(uint32_t rowBand=0;rowBand<Chunk/16;++rowBand)
            for(uint32_t kBand=0;kBand<KeyDim/16;++kBand)
                AscendC::LoadData(
                    l0a[rowBand*KeyDim*16+kBand*16*16],
                    leftL1[kBand*Chunk*16+rowBand*16*16],left);
        AscendC::LoadData2dTransposeParams right{};
        right.repeatTimes=1;
        right.srcStride=1;
        for(uint32_t colBand=0;colBand<Columns/16;++colBand)
            for(uint32_t kBand=0;kBand<KeyDim/16;++kBand)
                AscendC::LoadDataWithTranspose(
                    l0b[kBand*Columns*16+colBand*16*16],
                    stateL1[colBand*KeyDim*16+kBand*16*16],right);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::MmadParams mm{};
    mm.m=Chunk;mm.n=Columns;mm.k=KeyDim;mm.cmatrixInitVal=true;
    AscendC::Mmad(l0c,l0a,l0b,mm);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
#if !defined(KDA_C32_STATE_LAG_NO_TERM2)
    // Second term: same L0A, L0B refilled from the delta piece, accumulate into L0C.
    // Always use the explicit transpose loads here: BulkRight's descriptor is tuned
    // for the first-term source buffer and reusing it aborted on device.
    {
        AscendC::LoadData2dTransposeParams right2{};
        right2.repeatTimes=1;
        right2.srcStride=1;
        // Diagnostic split: read the same L1 buffer as the first term so the second
        // MMAD can be tested without the new delta operand.
#if defined(KDA_C32_STATE_LAG_MMAD2_FROM_STATE)
        auto term2Src = stateL1;
#else
        auto term2Src = deltaL1;
#endif
        for(uint32_t colBand=0;colBand<Columns/16;++colBand)
            for(uint32_t kBand=0;kBand<KeyDim/16;++kBand)
                AscendC::LoadDataWithTranspose(
                    l0b[kBand*Columns*16+colBand*16*16],
                    term2Src[colBand*KeyDim*16+kBand*16*16],right2);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::MmadParams mm2{};
    mm2.m=Chunk;mm2.n=Columns;mm2.k=KeyDim;mm2.cmatrixInitVal=false;
    AscendC::Mmad(l0c,l0a,l0b,mm2);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
#endif
    if constexpr (!KeepL0C) {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        auto store=AscendC::FixpipeParamsV220(
            Columns,Chunk,Chunk,Columns,false);
        store.quantPre=sizeof(DType)==2 ? QuantMode_t::F322BF16 : QuantMode_t::NoQuant;
        AscendC::Fixpipe<DType,float,ProjectNdOutput>(dOut,l0c,store);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// State-lag projection as ONE MMAD along a doubled K: the left factor is stacked with
// itself and the right operand stacks U = BF16(gamma*H_prev) over Delta =
// BF16(Delta_prev), so
//     [left | left] (32 x 2K) @ [U ; Delta] (2K x N) == left@U + left@Delta.
// This avoids accumulating two MMADs into the same L0C, which aborted on device.
// Requires L0A sized for 2K and L0B sized for 2K x N.
template <bool KeepL0C, uint32_t Columns = ValueDim, typename DType = float>
__aicore__ inline void ProjectState32ConcatK(
    AscendC::LocalTensor<bfloat16_t> leftL1,
    AscendC::LocalTensor<bfloat16_t> stateL1,
    AscendC::LocalTensor<bfloat16_t> deltaL1,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> l0c,
    AscendC::GlobalTensor<DType> dOut)
{
    constexpr uint32_t K = KeyDim;
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::LoadData2DParams left{};
    left.repeatTimes = 1;
    // Diagnostic: KDA_C32_STATE_LAG_CONCAT_K128 keeps only the first term so the
    // loading scheme can be checked independently of a 256-deep MMAD.
#if defined(KDA_C32_STATE_LAG_CONCAT_K128)
    constexpr uint32_t EffK = K;
#else
    constexpr uint32_t EffK = 2 * K;
#endif
    for (uint32_t rowBand = 0; rowBand < Chunk / 16; ++rowBand)
        for (uint32_t kBand = 0; kBand < K / 16; ++kBand) {
            AscendC::LoadData(l0a[rowBand * EffK * 16 + kBand * 16 * 16],
                              leftL1[kBand * Chunk * 16 + rowBand * 16 * 16], left);
#if !defined(KDA_C32_STATE_LAG_CONCAT_K128)
            AscendC::LoadData(l0a[rowBand * EffK * 16 + (kBand + K / 16) * 16 * 16],
                              leftL1[kBand * Chunk * 16 + rowBand * 16 * 16], left);
#endif
        }
    AscendC::LoadData2dTransposeParams right{};
    right.repeatTimes = 1;
    right.srcStride = 1;
    for (uint32_t colBand = 0; colBand < Columns / 16; ++colBand)
        for (uint32_t kBand = 0; kBand < K / 16; ++kBand) {
            AscendC::LoadDataWithTranspose(l0b[kBand * Columns * 16 + colBand * 16 * 16],
                                           stateL1[colBand * K * 16 + kBand * 16 * 16], right);
#if !defined(KDA_C32_STATE_LAG_CONCAT_K128)
            AscendC::LoadDataWithTranspose(
                l0b[(kBand + K / 16) * Columns * 16 + colBand * 16 * 16],
                deltaL1[colBand * K * 16 + kBand * 16 * 16], right);
#endif
        }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::MmadParams mm{};
    mm.m = Chunk; mm.n = Columns; mm.k = EffK; mm.cmatrixInitVal = true;
    AscendC::Mmad(l0c, l0a, l0b, mm);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    if constexpr (!KeepL0C) {
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        auto store = AscendC::FixpipeParamsV220(Columns, Chunk, Chunk, Columns, false);
        store.quantPre = sizeof(DType) == 2 ? QuantMode_t::F322BF16 : QuantMode_t::NoQuant;
        AscendC::Fixpipe<DType, float, ProjectNdOutput>(dOut, l0c, store);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// S8b consumes the full NZ E left by ProjectState32<true>. A is 32x32 BF16
// and Y is 32x128 BF16 in L1 NZ. The MMAD must accumulate into E; the final
// Fixpipe writes BF16 at the caller's actual row stride (128 for head-major,
// H*128 for BSND). It adds no output adaptation launch.
template <uint32_t Columns = ValueDim>
__aicore__ inline void AccumulateOutput32(
    AscendC::LocalTensor<bfloat16_t> aL1,
    AscendC::LocalTensor<bfloat16_t> yL1,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> eL0c,
    AscendC::GlobalTensor<bfloat16_t> output,
    uint32_t outputRowStride)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::LoadData2DParams left{};
    left.repeatTimes=1;
    for(uint32_t rowBand=0;rowBand<Chunk/16;++rowBand)
        for(uint32_t kBand=0;kBand<Chunk/16;++kBand)
            AscendC::LoadData(
                l0a[rowBand*Chunk*16+kBand*16*16],
                aL1[kBand*Chunk*16+rowBand*16*16],left);
    AscendC::LoadData2dTransposeParams right{};
    right.repeatTimes=1;
    right.srcStride=1;
    for(uint32_t colBand=0;colBand<Columns/16;++colBand)
        for(uint32_t kBand=0;kBand<Chunk/16;++kBand)
            AscendC::LoadDataWithTranspose(
                l0b[kBand*Columns*16+colBand*16*16],
                yL1[colBand*Chunk*16+kBand*16*16],right);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::MmadParams mm{};
    mm.m=Chunk;mm.n=Columns;mm.k=Chunk;mm.cmatrixInitVal=false;
    AscendC::Mmad(eL0c,l0a,l0b,mm);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
    auto store=AscendC::FixpipeParamsV220(
        Columns,Chunk,Chunk,outputRowStride,false);
    store.quantPre=QuantMode_t::F322BF16;
    AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(output,eL0c,store);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace KdaForward::Arch22::Chunk32
