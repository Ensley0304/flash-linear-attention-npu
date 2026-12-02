// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "chunk_kda_fwd_32_layout.h"

namespace KdaForward::Arch22::Chunk32 {
constexpr AscendC::FixpipeConfig DeltaNdOutput{AscendC::CO2Layout::ROW_MAJOR, false};

// S6: Delta[128,128] = Kres[32,128]^T @ Y[32,128]. Both BF16 inputs
// remain NZ in L1. The complete 64 KiB FP32 Delta occupies one L0C slot;
// the caller must wait for every Fixpipe before releasing Delta to S7.
__aicore__ inline void ComputeDelta32(
    AscendC::LocalTensor<bfloat16_t> kresL1,
    AscendC::LocalTensor<bfloat16_t> yL1,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> deltaL0c,
    AscendC::GlobalTensor<float> deltaGm)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::LoadData2dTransposeParams left{};
    left.repeatTimes=Chunk/16;
    left.srcStride=1;
    for (uint32_t keyBand=0;keyBand<KeyDim/16;++keyBand)
        AscendC::LoadDataWithTranspose(
            l0a[keyBand*Chunk*16],kresL1[keyBand*Chunk*16],left);
    AscendC::LoadData2dTransposeParams right{};
    right.repeatTimes=1;
    right.srcStride=1;
    for (uint32_t valueBand=0;valueBand<ValueDim/16;++valueBand)
        for (uint32_t kBand=0;kBand<Chunk/16;++kBand)
            AscendC::LoadDataWithTranspose(
                l0b[kBand*ValueDim*16+valueBand*16*16],
                yL1[valueBand*Chunk*16+kBand*16*16],right);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::MmadParams mm{};
    mm.m=KeyDim;mm.n=ValueDim;mm.k=Chunk;mm.cmatrixInitVal=true;
    AscendC::Mmad(deltaL0c,l0a,l0b,mm);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
    auto store=AscendC::FixpipeParamsV220(KeyDim,ValueDim,KeyDim,ValueDim,false);
    store.quantPre=QuantMode_t::NoQuant;
    AscendC::Fixpipe<float,float,DeltaNdOutput>(deltaGm,deltaL0c,store);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace KdaForward::Arch22::Chunk32
