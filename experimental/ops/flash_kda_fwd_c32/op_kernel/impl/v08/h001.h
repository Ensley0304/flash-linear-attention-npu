// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
#include "h010.h"
namespace FLC32V08_KdaForward::FLC32V08_Arch22::FLC32V08_Chunk32 {
// Source NZ fractal: [kBand][rowBand], destination L0A: [rowBand][kBand].
// One repeat moves one 16x16 BF16 fractal (512 B); dstGap=0 is contiguous.
template <uint32_t Rows,uint32_t K>
__aicore__ inline void BulkLeft(AscendC::LocalTensor<bfloat16_t> dst,
                                  AscendC::LocalTensor<bfloat16_t> src) {
    static_assert(Rows%16==0 && K%16==0 && K/16<=255);
    AscendC::LoadData2DParams p{};
    p.repeatTimes=K/16;p.srcStride=Rows/16;p.dstGap=0;p.ifTranspose=false;
    for(uint32_t row=0;row<Rows/16;++row)
        AscendC::LoadData(dst[row*K*16],src[row*256],p);
}
// Source NZ [nBand][kBand], L0B [kBand][nBand], with a transpose in each fractal.
template <uint32_t K,uint32_t N>
__aicore__ inline void BulkRight(AscendC::LocalTensor<bfloat16_t> dst,
                                   AscendC::LocalTensor<bfloat16_t> src) {
    static_assert(K%16==0 && N%16==0 && N/16<=255);
    AscendC::LoadData2DParams p{};
    p.repeatTimes=N/16;p.srcStride=K/16;p.dstGap=0;p.ifTranspose=true;
    for(uint32_t k=0;k<K/16;++k)
        AscendC::LoadData(dst[k*N*16],src[k*256],p);
}
__aicore__ inline void BulkDeltaLeft(AscendC::LocalTensor<bfloat16_t> dst,
                                        AscendC::LocalTensor<bfloat16_t> src) {
    // Transpose the same contiguous 16 fractals used by the old eight repeats-of-two.
    AscendC::LoadData2DParams p{};
    p.repeatTimes=KeyDim*Chunk/256;p.srcStride=1;p.dstGap=0;p.ifTranspose=true;
    AscendC::LoadData(dst,src,p);
}
} // namespace FLC32V08_KdaForward::FLC32V08_Arch22::FLC32V08_Chunk32
