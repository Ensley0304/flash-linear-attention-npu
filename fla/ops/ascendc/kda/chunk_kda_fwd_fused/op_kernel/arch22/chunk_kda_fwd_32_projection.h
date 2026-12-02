// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "chunk_kda_fwd_32_layout.h"

namespace KdaForward::Arch22::Chunk32 {
constexpr AscendC::FixpipeConfig ProjectNdOutput{AscendC::CO2Layout::ROW_MAJOR, false};

// Input ND matrices are loaded into their own NZ regions of L1. The caller
// keeps them live until every Cube consumer has finished reading L0A/B.
__aicore__ inline void LoadProjectFactor32(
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

__aicore__ inline void LoadProjectState128(
    AscendC::LocalTensor<bfloat16_t> dst,
    AscendC::GlobalTensor<bfloat16_t> src)
{
    AscendC::Nd2NzParams copy{};
    copy.ndNum = 1;
    copy.nValue = KeyDim;
    copy.dValue = ValueDim;
    copy.srcDValue = ValueDim;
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
// dedicated 16 KiB L0C bank and leaves it there until S8b. The two paths
// use identical MMAD geometry; KeepL0C determines whether Fixpipe runs.
template <bool KeepL0C>
__aicore__ inline void ProjectState32(
    AscendC::LocalTensor<bfloat16_t> leftL1,
    AscendC::LocalTensor<bfloat16_t> stateL1,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> l0c,
    AscendC::GlobalTensor<float> dOut)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    if constexpr (!KeepL0C) {
        // S3 alone can use a full 32x128 result; S8a keeps the original
        // tile geometry until S8b's retained-E accumulation is retimed.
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
        for(uint32_t colBand=0;colBand<ValueDim/16;++colBand)
            for(uint32_t kBand=0;kBand<KeyDim/16;++kBand)
                AscendC::LoadDataWithTranspose(
                    l0b[kBand*ValueDim*16+colBand*16*16],
                    stateL1[colBand*KeyDim*16+kBand*16*16],right);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
        AscendC::MmadParams mm{};
        mm.m=Chunk;mm.n=ValueDim;mm.k=KeyDim;mm.cmatrixInitVal=true;
        AscendC::Mmad(l0c,l0a,l0b,mm);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        // DAV_2201 full-width Fixpipe into GM is not safe for this M=32
        // result shape; use the full MMAD's NZ L0C tiles individually.
        for(uint32_t colBand=0;colBand<ValueDim/16;++colBand)
            for(uint32_t rowBand=0;rowBand<Chunk/16;++rowBand) {
                auto store=AscendC::FixpipeParamsV220(
                    16,16,16,ValueDim,false);
                store.quantPre=QuantMode_t::NoQuant;
                AscendC::Fixpipe<float,float,ProjectNdOutput>(
                    dOut[rowBand*16*ValueDim+colBand*16],
                    l0c[colBand*Chunk*16+rowBand*16*16],store);
            }
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }
    for (uint32_t rowBand = 0; rowBand < 2; ++rowBand) {
        for (uint32_t colBand = 0; colBand < ValueDim / 16; ++colBand) {
            LoadProjectLeft16x128(l0a, leftL1, rowBand);
            LoadProjectRight128x16(l0b, stateL1, colBand);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
            auto tile = l0c[(rowBand * (ValueDim / 16) + colBand) * 16 * 16];
            AscendC::MmadParams mm{};
            mm.m = 16;
            mm.n = 16;
            mm.k = KeyDim;
            mm.cmatrixInitVal = true;
            AscendC::Mmad(tile, l0a, l0b, mm);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
            if constexpr (!KeepL0C) {
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
                auto store = AscendC::FixpipeParamsV220(16,16,16,ValueDim,false);
                store.quantPre = QuantMode_t::NoQuant;
                AscendC::Fixpipe<float,float,ProjectNdOutput>(
                    dOut[rowBand * 16 * ValueDim + colBand * 16],tile,store);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
            }
            // Validate a narrower fence schedule before overlap/retiming.
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

// S8b consumes the E tiles left by ProjectState32<true>. A is 32x32 BF16
// and Y is 32x128 BF16 in L1 NZ. The MMAD must accumulate into E; the final
// Fixpipe writes BF16 at the caller's actual row stride (128 for head-major,
// H*128 for BSND). It adds no output adaptation launch.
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
    for (uint32_t rowBand = 0; rowBand < 2; ++rowBand) {
        for (uint32_t colBand = 0; colBand < ValueDim / 16; ++colBand) {
            AscendC::LoadData2DParams left{};
            left.repeatTimes = Chunk / 16;
            left.srcStride = Chunk / 16;
            AscendC::LoadData(l0a, aL1[rowBand * 16 * 16], left);
            AscendC::LoadData2dTransposeParams right{};
            right.repeatTimes = Chunk / 16;
            right.srcStride = 1;
            AscendC::LoadDataWithTranspose(l0b, yL1[colBand * Chunk * 16], right);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
            auto tile = eL0c[(rowBand * (ValueDim / 16) + colBand) * 16 * 16];
            AscendC::MmadParams mm{};
            mm.m = 16;
            mm.n = 16;
            mm.k = Chunk;
            mm.cmatrixInitVal = false;
            AscendC::Mmad(tile,l0a,l0b,mm);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
            auto store = AscendC::FixpipeParamsV220(16,16,16,outputRowStride,false);
            store.quantPre = QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(
                output[rowBand * 16 * outputRowStride + colBand * 16],tile,store);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

} // namespace KdaForward::Arch22::Chunk32
