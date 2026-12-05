// Private online rank representation of the state map. No public routing.
#pragma once
#include "chunk_kda_fwd_32_map_full.h"
namespace KdaForward::Arch22::Chunk32::StateMapFull {
__aicore__ inline void ConsumeRank(GM_ADDR factors,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config)
{
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t head=Repair::Group(),heads=uint32_t(cfg->heads),chunks=uint32_t(cfg->chunks);
    if(head>=heads)return;
    GM_ADDR scratch=workspace+ScratchOffset+head*RecordBytes;
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> state,r,corr,dbf,f,prod,out;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));
    r.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+P));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));
    dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    AscendC::GlobalTensor<float> d,bias,u;
    d.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,160*KiB);pipe.InitBuffer(l0a,64*KiB);pipe.InitBuffer(l0b,SlotsL0BBytes);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents e;e.Init<true>(pipe);ConsumerL0Slots slots;slots.Init(aa,bb,cc);slots.BeginTask();
    auto stateWritten=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE2>();
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(4);
    AscendC::GlobalTensor<bfloat16_t> ident;ident.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+IdentityOffset));
    LoadProjectState128(nz[128*KiB/2],ident);
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,84*KiB);
    auto hh=ub.GetWithOffset<float>(8192,0),other=ub.GetWithOffset<float>(8192,32*KiB);
    auto rounded=ub.GetWithOffset<bfloat16_t>(8192,64*KiB);
    auto gamma=ub.GetWithOffset<float>(64,80*KiB),rows=ub.GetWithOffset<float>(512,81*KiB);
    if(cfg->hasInitial) {
        AscendC::GlobalTensor<float> init;init.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initial+uint64_t(head)*65536));
        AscendC::DataCopy(hh,init[lane*8192],8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Cast(rounded,hh,AscendC::RoundMode::CAST_RINT,8192);
    } else AscendC::Duplicate(rounded,static_cast<bfloat16_t>(0),8192);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(state[lane*8192],rounded,8192);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(4);
#endif
    for(uint32_t chunk=0;chunk<chunks;++chunk) {
        const uint32_t job=chunk*heads+head;
        GM_ADDR pbase=workspace+ProductsOffset+uint64_t(job)*Product<false>::Bytes;
        prod.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pbase));
        f.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(factors+uint64_t(job)*29*KiB));
        bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pbase+Product<false>::B));
        u.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pbase+Product<false>::U));
#if defined(__DAV_C220_CUBE__)
        LoadProjectState128(nz[24*KiB/2],state);
        LoadProjectFactor32(nz,prod[Product<false>::W/2]);LoadProjectFactor32(nz[8*KiB/2],f);
        LoadProjectFactor32(nz[88*KiB/2],prod[Product<false>::NegK/2]);
        AscendC::Nd2NzParams m{};m.ndNum=1;m.nValue=32;m.dValue=32;m.srcDValue=32;m.dstNzNStride=1;m.dstNzC0Stride=32;
        AscendC::DataCopy(nz[16*KiB/2],f[26*KiB/2],m);
        slots.LoadD<128>(nz,nz[24*KiB/2]);slots.IssueD<128,true>(d);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(MapCubeFlag(chunk,0));
        slots.IssueE<128>(nz[8*KiB/2],0);
        // E shares B0 with the following identity product; retire E first.
        AscendC::SetFlag<AscendC::HardEvent::M_S>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_S>(static_cast<event_t>(e.input));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapVecFlag(chunk,0));
        LoadProjectState128(nz[56*KiB/2],r);
        MapDot128<128,false,true,false,true>(nz[128*KiB/2],nz[56*KiB/2],aa[32*KiB/2],bb,cc[64*KiB/4],state,e);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapVecFlag(chunk,1));
        LoadProjectFactor32(nz[120*KiB/2],dbf);
        MapDot128<32,true,false,true,true>(nz[88*KiB/2],nz[120*KiB/2],aa[32*KiB/2],bb,cc[64*KiB/4],state,e);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(MapCubeFlag(chunk,1));
        // Y/D-ready precedes this state FIX. It cannot protect the next
        // iteration's MTE2 state read, unlike the original consumer's late Y.
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(stateWritten));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(stateWritten));
        LoadProjectFactor32(nz[120*KiB/2],corr);slots.GmToL1Ready();
        BulkRight<32,128>(bb[40*KiB/2],nz[120*KiB/2]);
        slots.IssueOutput<128>(nz[16*KiB/2],out[(uint64_t(chunk)*32*heads+head)*128],heads*128,0,chunk);
#elif defined(__DAV_C220_VEC__)
        AscendC::GlobalTensor<float> mg;mg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(factors+uint64_t(job)*29*KiB+28*KiB));
        AscendC::DataCopy(rounded,state[lane*8192],8192);AscendC::DataCopy(other,bias[lane*8192],8192);
        AscendC::DataCopy(gamma,mg[32+lane*64],64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        PrepareScaledState64(rounded,gamma,hh,rows);
        AscendC::Add(hh,hh,other,8192);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,hh,AscendC::RoundMode::CAST_RINT,8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(r[lane*8192],rounded,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(MapVecFlag(chunk,0));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapCubeFlag(chunk,0));
        AscendC::DataCopy(hh,d[lane*2048],2048);AscendC::DataCopy(other,u[lane*2048],2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Cast(rounded,hh,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::PipeBarrier<PIPE_V>(); // D must be read before hh is overwritten by Y.
        AscendC::Sub(hh,other,hh,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded[2048],hh,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(dbf[lane*2048],rounded,2048);AscendC::DataCopy(corr[lane*2048],rounded[2048],2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(MapVecFlag(chunk,1));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapCubeFlag(chunk,1));
        if(cfg->exportState && chunk+1==chunks) {
            AscendC::DataCopy(rounded,state[lane*8192],8192);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(hh,rounded,AscendC::RoundMode::CAST_NONE,8192);
            AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final+uint64_t(head)*65536));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(fg[lane*8192],hh,8192);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C220_CUBE__)
    slots.EndTask();slots.Release();e.Release<true>(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(stateWritten);
#endif
}
}
