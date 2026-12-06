// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "kernel_operator.h"
#include "h011.h"
#include "h001.h"

namespace FLC32V06_KdaForward::FLC32V06_Arch22::FLC32V06_Chunk32 {
constexpr AscendC::FixpipeConfig YNzOutput{AscendC::CO2Layout::NZ, false};

// S5: Y = M[32,32] @ Ccorr[32,128]. Both inputs are BF16 NZ in L1;
// Y is rounded BF16 directly into its resident NZ L1 region on DAV_2201.
// No GM Y relay or separate launch is involved. The L0C tile is a short
// result slot and must not alias S8a's retained E bank.
template <uint32_t Columns = ValueDim, bool ColumnBandFixpipe = false, bool BulkCopy = false>
__aicore__ inline void ComputeY32(
    AscendC::LocalTensor<bfloat16_t> mL1,
    AscendC::LocalTensor<bfloat16_t> cL1,
    AscendC::LocalTensor<bfloat16_t> yL1,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> shortL0c)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    // M is NZ [K/16,M/16]; L0A for this MMAD is [M/16,K/16].
    if constexpr (BulkCopy) {
        BulkLeft<Chunk,Chunk>(l0a,mL1);
        BulkRight<Chunk,Columns>(l0b,cL1);
    } else {
    AscendC::LoadData2DParams left{};
    left.repeatTimes=1;
    for (uint32_t rowBand=0;rowBand<Chunk/16;++rowBand)
        for (uint32_t kBand=0;kBand<Chunk/16;++kBand)
            AscendC::LoadData(
                l0a[rowBand*Chunk*16+kBand*16*16],
                mL1[kBand*Chunk*16+rowBand*16*16],left);
    // L0B's full-matrix order is [K/16,N/16], as validated by S6.
    AscendC::LoadData2dTransposeParams right{};
    right.repeatTimes=1;
    right.srcStride=1;
    for (uint32_t colBand=0;colBand<Columns/16;++colBand)
        for (uint32_t kBand=0;kBand<Chunk/16;++kBand)
            AscendC::LoadDataWithTranspose(
                l0b[kBand*Columns*16+colBand*16*16],
                cL1[colBand*Chunk*16+kBand*16*16],right);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::MmadParams mm{};
    mm.m=Chunk;mm.n=Columns;mm.k=Chunk;mm.cmatrixInitVal=true;
    AscendC::Mmad(shortL0c,l0a,l0b,mm);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
    AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
    if constexpr (ColumnBandFixpipe) {
        for (uint32_t colBand=0;colBand<Columns/16;++colBand) {
            // One 32x16 NZ column band includes both 16-row fractals.
            auto store=AscendC::FixpipeParamsV220(16,Chunk,Chunk,Chunk,false);
            store.quantPre=QuantMode_t::F322BF16;
            const uint32_t off=colBand*Chunk*16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(
                yL1[off],shortL0c[off],store);
        }
    } else {
        for (uint32_t colBand=0;colBand<Columns/16;++colBand) {
            for (uint32_t rowBand=0;rowBand<Chunk/16;++rowBand) {
                auto store=AscendC::FixpipeParamsV220(16,16,16,Chunk,false);
                store.quantPre=QuantMode_t::F322BF16;
                uint32_t off=colBand*Chunk*16+rowBand*16*16;
                AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(
                    yL1[off],shortL0c[off],store);
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace FLC32V06_KdaForward::FLC32V06_Arch22::FLC32V06_Chunk32
