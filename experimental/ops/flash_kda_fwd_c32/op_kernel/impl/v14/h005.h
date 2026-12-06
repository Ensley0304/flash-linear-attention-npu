// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "h011.h"
#include "h001.h"

namespace FLC32V14_KdaForward::FLC32V14_Arch22::FLC32V14_Chunk32 {
constexpr AscendC::FixpipeConfig DeltaNdOutput{AscendC::CO2Layout::ROW_MAJOR, false};

// S6: Delta[128,128] = Kres[32,128]^T @ Y[32,128]. Both BF16 inputs
// remain NZ in L1. The complete 64 KiB FP32 Delta occupies one L0C slot;
// the caller must wait for every Fixpipe before releasing Delta to S7.
template <uint32_t Columns = ValueDim, bool BulkCopy = false, typename DeltaType = float>
__aicore__ inline void ComputeDelta32(
    AscendC::LocalTensor<bfloat16_t> kresL1,
    AscendC::LocalTensor<bfloat16_t> yL1,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> deltaL0c,
    AscendC::GlobalTensor<DeltaType> deltaGm)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    if constexpr (BulkCopy) {
        BulkDeltaLeft(l0a,kresL1);
        BulkRight<Chunk,Columns>(l0b,yL1);
    } else {
    AscendC::LoadData2dTransposeParams left{};
    left.repeatTimes=Chunk/16;
    left.srcStride=1;
    for (uint32_t keyBand=0;keyBand<KeyDim/16;++keyBand)
        AscendC::LoadDataWithTranspose(
            l0a[keyBand*Chunk*16],kresL1[keyBand*Chunk*16],left);
    AscendC::LoadData2dTransposeParams right{};
    right.repeatTimes=1;
    right.srcStride=1;
    for (uint32_t valueBand=0;valueBand<Columns/16;++valueBand)
        for (uint32_t kBand=0;kBand<Chunk/16;++kBand)
            AscendC::LoadDataWithTranspose(
                l0b[kBand*Columns*16+valueBand*16*16],
                yL1[valueBand*Chunk*16+kBand*16*16],right);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::MmadParams mm{};
    mm.m=KeyDim;mm.n=Columns;mm.k=Chunk;mm.cmatrixInitVal=true;
    AscendC::Mmad(deltaL0c,l0a,l0b,mm);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
    // FixpipeParamsV220 takes N, M, source-M stride, destination-D stride.
    // The 128x64 value slice needs N=64 and M=128; the full 128x128 path
    // previously hid this interchange because both dimensions were equal.
    auto store=AscendC::FixpipeParamsV220(Columns,KeyDim,KeyDim,Columns,false);
    store.quantPre=sizeof(DeltaType)==2 ? QuantMode_t::F322BF16 : QuantMode_t::NoQuant;
    AscendC::Fixpipe<DeltaType,float,DeltaNdOutput>(deltaGm,deltaL0c,store);
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace FLC32V14_KdaForward::FLC32V14_Arch22::FLC32V14_Chunk32
