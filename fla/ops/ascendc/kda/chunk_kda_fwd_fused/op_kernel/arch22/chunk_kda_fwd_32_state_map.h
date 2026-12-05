// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_32_wu.h"
#include "chunk_kda_fwd_32_delta.h"
namespace KdaForward::Arch22::Chunk32 {
constexpr uint32_t MapOperandsBytes=16*KiB,MapProductsBytes=128*KiB,MapDiagnosticBytes=224*KiB;
__aicore__ inline uint32_t MapVecFlag(uint32_t j,uint32_t s) {return ((j*2+s)/15)&1U;}
__aicore__ inline uint32_t MapCubeFlag(uint32_t j,uint32_t s) {return 2+(((j*2+s)/15)&1U);}
#if defined(__DAV_C220_CUBE__)
// Private helpers own their flags through the same TPipe as their buffers.
struct MapEvents {
    AscendC::TEventID gm,load,input,result,free,l1;
    template<bool ScalarRetire=false> __aicore__ void Init(AscendC::TPipe& p) {
        gm=p.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();load=p.AllocEventID<AscendC::HardEvent::MTE1_M>();
        if constexpr(ScalarRetire)input=p.AllocEventID<AscendC::HardEvent::M_S>();
        else input=p.AllocEventID<AscendC::HardEvent::M_MTE1>();
        result=p.AllocEventID<AscendC::HardEvent::M_FIX>();
        free=p.AllocEventID<AscendC::HardEvent::FIX_M>();l1=p.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    }
    template<bool ScalarRetire=false> __aicore__ void Release(AscendC::TPipe& p) {
        p.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(gm);p.ReleaseEventID<AscendC::HardEvent::MTE1_M>(load);
        if constexpr(ScalarRetire)p.ReleaseEventID<AscendC::HardEvent::M_S>(input);
        else p.ReleaseEventID<AscendC::HardEvent::M_MTE1>(input);
        p.ReleaseEventID<AscendC::HardEvent::M_FIX>(result);
        p.ReleaseEventID<AscendC::HardEvent::FIX_M>(free);p.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(l1);
    }
};
template<uint32_t K,bool TransposeLeft,bool Initialize=true,bool Store=true,bool ScalarRetire=false,typename OutputType=float,uint32_t Columns=128>
__aicore__ inline void MapDot128(AscendC::LocalTensor<bfloat16_t> left,
    AscendC::LocalTensor<bfloat16_t> right,AscendC::LocalTensor<bfloat16_t> a,
    AscendC::LocalTensor<bfloat16_t> b,AscendC::LocalTensor<float> c,
    AscendC::GlobalTensor<OutputType> output,MapEvents& e)
{
    static_assert(K==32 || K==128);
    static_assert(Columns==64 || Columns==128);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
    if constexpr(TransposeLeft) {static_assert(K==32);BulkDeltaLeft(a,left);}
    else BulkLeft<128,K>(a,left);
    BulkRight<K,Columns>(b,right);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
    AscendC::MmadParams mm{};mm.m=128;mm.n=Columns;mm.k=K;mm.cmatrixInitVal=Initialize;
    AscendC::Mmad(c,a,b,mm);
    if constexpr(ScalarRetire) {
        AscendC::SetFlag<AscendC::HardEvent::M_S>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_S>(static_cast<event_t>(e.input));
    } else {
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));
    }
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
    if constexpr(Store) {
        auto p=AscendC::FixpipeParamsV220(Columns,128,128,Columns,false);
        p.quantPre=sizeof(OutputType)==2?QuantMode_t::F322BF16:QuantMode_t::NoQuant;
        AscendC::Fixpipe<OutputType,float,DeltaNdOutput>(output,c,p);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
}
#endif
}
