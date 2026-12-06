// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_32.h"
#include "chunk_kda_fwd_32_bulk_copy.h"
namespace KdaForward::Arch22::Chunk32 {
constexpr uint32_t WuProductBytes=24*KiB; // BF16 W, then ND FP32 U.
constexpr uint32_t WuProbeBytes=56*KiB; // FP32 W/D, BF16 Y/betaV/betaK.
__aicore__ inline uint32_t WuVecFlag(uint32_t j,uint32_t s) {return ((j*2+s)/15)&1U;}
__aicore__ inline uint32_t WuCubeFlag(uint32_t j) {return 2+((j/15)&1U);}
#if defined(__DAV_C220_VEC__)
__aicore__ inline void WuBeta16(AscendC::LocalTensor<bfloat16_t> raw,
    AscendC::LocalTensor<float> beta,AscendC::LocalTensor<float> work,
    AscendC::LocalTensor<float> rows,AscendC::LocalTensor<bfloat16_t> result)
{
    AscendC::Cast(work,raw,AscendC::RoundMode::CAST_NONE,2048);
    AscendC::Brcb(rows,beta,2,{1,8});AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});
    AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(result,work,AscendC::RoundMode::CAST_RINT,2048);
    AscendC::PipeBarrier<PIPE_V>();
}
#endif
#if defined(__DAV_C220_CUBE__)
// No L1->L0C initial-value preload. Every product starts from a zero C matrix.
template<bool StoreFp32=true>
__aicore__ inline void WuProduct32(AscendC::LocalTensor<bfloat16_t> m,
    AscendC::LocalTensor<bfloat16_t> right,AscendC::LocalTensor<bfloat16_t> a,
    AscendC::LocalTensor<bfloat16_t> b,AscendC::LocalTensor<float> c,
    AscendC::GlobalTensor<float> fp32,AscendC::GlobalTensor<bfloat16_t> bf16,
    bool storeBf16)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    BulkLeft<Chunk,Chunk>(a,m);BulkRight<Chunk,ValueDim>(b,right);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
    AscendC::MmadParams mm{};mm.m=32;mm.n=128;mm.k=32;mm.cmatrixInitVal=true;
    AscendC::Mmad(c,a,b,mm);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(0);AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(0);
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
    auto p=AscendC::FixpipeParamsV220(128,32,32,128,false);p.quantPre=QuantMode_t::NoQuant;
    if constexpr(StoreFp32)AscendC::Fixpipe<float,float,ProjectNdOutput>(fp32,c,p);
    if(storeBf16) {
        p.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(bf16,c,p);
    }
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
}
