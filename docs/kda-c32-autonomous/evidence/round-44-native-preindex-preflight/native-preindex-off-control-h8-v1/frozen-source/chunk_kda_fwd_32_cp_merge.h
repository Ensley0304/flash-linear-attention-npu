// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_32_cp_contract.h"
#include "chunk_kda_fwd_32_bulk_copy.h"
#include "chunk_kda_fwd_32_projection.h"
namespace KdaForward::Arch22::Chunk32::Cp {
__aicore__ inline void MergeSeed(GM_ADDR workspace,uint32_t head,uint32_t segment,uint32_t segments) {
    const uint64_t slot=StateSlot(head,segment,segments),next=StateSlot(head,segment+1,segments);
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> f,seed,g,out;
    AscendC::GlobalTensor<float> product;
    f.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+FOffset+slot));
    g.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+GOffset+slot));
    seed.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+SeedOffset+slot));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+SeedOffset+next));
    product.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace+ProductOffset+head*65536));
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,40*KiB);pipe.InitBuffer(l0a,8*KiB);
    pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,16*KiB);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();
    auto cc=l0c.Get<float>();
    auto gmReady=pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    auto loadReady=pipe.AllocEventID<AscendC::HardEvent::MTE1_M>();
    auto inputFree=pipe.AllocEventID<AscendC::HardEvent::M_MTE1>();
    auto resultReady=pipe.AllocEventID<AscendC::HardEvent::M_FIX>();
    auto resultFree=pipe.AllocEventID<AscendC::HardEvent::FIX_M>();
    auto l1Free=pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    AscendC::Nd2NzParams right{};right.ndNum=1;right.nValue=128;right.dValue=128;
    right.srcDValue=128;right.dstNzNStride=1;right.dstNzC0Stride=128;
    AscendC::DataCopy(nz[4096],seed,right);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(gmReady));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(gmReady));
    BulkRight<128,128>(bb,nz[4096]);
    for(uint32_t stripe=0;stripe<4;++stripe) {
        AscendC::Nd2NzParams left{};left.ndNum=1;left.nValue=32;left.dValue=128;
        left.srcDValue=128;left.dstNzNStride=1;left.dstNzC0Stride=32;
        AscendC::DataCopy(nz,f[stripe*4096],left);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(gmReady));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(gmReady));
        BulkLeft<32,128>(aa,nz);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(loadReady));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(loadReady));
        AscendC::MmadParams mm{};mm.m=32;mm.n=128;mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc,aa,bb,mm);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(inputFree));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(inputFree));
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(resultReady));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(resultReady));
        auto p=AscendC::FixpipeParamsV220(128,32,32,128,false);p.quantPre=QuantMode_t::NoQuant;
        AscendC::Fixpipe<float,float,ProjectNdOutput>(product[stripe*4096],cc,p);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(resultFree));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(resultFree));
        // Protect L1 stripe overwrite, independent of the L0A retirement.
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Free));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Free));
    }
    AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(10);
    AscendC::PipeBarrier<PIPE_ALL>();
    pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(gmReady);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE1_M>(loadReady);
    pipe.ReleaseEventID<AscendC::HardEvent::M_MTE1>(inputFree);
    pipe.ReleaseEventID<AscendC::HardEvent::M_FIX>(resultReady);
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_M>(resultFree);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(l1Free);
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,96*KiB);
    auto pp=ub.GetWithOffset<float>(8192,0),gg=ub.GetWithOffset<float>(8192,32*KiB);
    auto raw=ub.GetWithOffset<bfloat16_t>(8192,64*KiB),result=ub.GetWithOffset<bfloat16_t>(8192,80*KiB);
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(10);
    AscendC::DataCopy(pp,product[lane*8192],8192);AscendC::DataCopy(raw,g[lane*8192],8192);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Cast(gg,raw,AscendC::RoundMode::CAST_NONE,8192);AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(pp,pp,gg,8192);AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(result,pp,AscendC::RoundMode::CAST_RINT,8192);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(out[lane*8192],result,8192);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#endif
    AscendC::PipeBarrier<PIPE_ALL>();
}
}
