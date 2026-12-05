// Private online rank representation of the state map. No public routing.
#pragma once
#include "chunk_kda_fwd_32_map_full.h"
#include "chunk_kda_fwd_32_map_pool_contract.h"
namespace KdaForward::Arch22::Chunk32::StateMapFull {
template<bool Pool=false>
__aicore__ inline void ConsumeRank(GM_ADDR factors,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config)
{
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    constexpr uint32_t Bands=Pool?RankPool::Bands:1,Columns=128/Bands,StateHalf=64*Columns,YHalf=16*Columns;
    const uint32_t heads=uint32_t(cfg->heads),chunks=uint32_t(cfg->chunks);
    const uint32_t ordinal=Repair::Group()-(Pool?20-heads*Bands:0),head=ordinal/Bands,band=ordinal%Bands;
    if(head>=heads)return;
    GM_ADDR scratch=workspace+(Pool?RankPool::Scratch(heads):ScratchOffset)+ordinal*RecordBytes;
    GM_ADDR flagBase=workspace+RankPool::Flags(heads);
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
    AscendC::TEventID readsRetired{};if constexpr(Pool)readsRetired=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(4);
    AscendC::GlobalTensor<bfloat16_t> ident;ident.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+(Pool?RankPool::Identity(heads):IdentityOffset)));
    LoadProjectState128(nz[128*KiB/2],ident);
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,84*KiB);
    auto hh=ub.GetWithOffset<float>(8192,0),other=ub.GetWithOffset<float>(8192,32*KiB);
    auto rounded=ub.GetWithOffset<bfloat16_t>(8192,64*KiB);
    auto gamma=ub.GetWithOffset<float>(64,80*KiB),rows=ub.GetWithOffset<float>(512,81*KiB);
    if(cfg->hasInitial) {
        AscendC::GlobalTensor<float> init;init.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initial+uint64_t(head)*65536));
        AscendC::DataCopyParams rows{64,uint16_t(Columns/8),uint16_t((128-Columns)/8),0};
        if constexpr(Columns==128)AscendC::DataCopy(hh,init[lane*8192],8192);
        else AscendC::DataCopy(hh,init[lane*64*128+band*Columns],rows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Cast(rounded,hh,AscendC::RoundMode::CAST_RINT,StateHalf);
    } else AscendC::Duplicate(rounded,static_cast<bfloat16_t>(0),StateHalf);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(state[lane*StateHalf],rounded,StateHalf);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(4);
#endif
    for(uint32_t chunk=0;chunk<chunks;++chunk) {
        const uint32_t job=chunk*heads+head;
        const uint32_t slot=chunk%PcSlots,producerCount=20-heads*Bands,owner=(job/producerCount)&1U;
        if constexpr(Pool)PcWaitEpoch(PcSolveEpochPtr(flagBase,2*heads*Bands,slot,2*head+owner),chunk/PcSlots+1);
        GM_ADDR pbase=Pool?workspace+uint64_t(head)*RankPool::HeadBytes+slot*RankPool::SlotBytes:
            workspace+ProductsOffset+uint64_t(job)*Product<false>::Bytes;
        GM_ADDR factorBase=Pool?pbase+QplusP:factors+uint64_t(job)*29*KiB;
        constexpr uint32_t bOffset=Pool?RankPool::B:Product<false>::B;
        constexpr uint32_t wOffset=Pool?RankPool::W:Product<false>::W;
        constexpr uint32_t uOffset=Pool?RankPool::U:Product<false>::U;
        constexpr uint32_t kOffset=Pool?RankPool::NegK:Product<false>::NegK;
        prod.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pbase));
        f.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(factorBase));
        bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pbase+bOffset));
        u.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pbase+uOffset));
#if defined(__DAV_C220_CUBE__)
        LoadProjectState128<Columns>(nz[24*KiB/2],state);
        LoadProjectFactor32(nz,prod[wOffset/2]);LoadProjectFactor32(nz[8*KiB/2],f);
        LoadProjectFactor32(nz[88*KiB/2],prod[kOffset/2]);
        AscendC::Nd2NzParams m{};m.ndNum=1;m.nValue=32;m.dValue=32;m.srcDValue=32;m.dstNzNStride=1;m.dstNzC0Stride=32;
        AscendC::DataCopy(nz[16*KiB/2],f[26*KiB/2],m);
        slots.LoadD<Columns>(nz,nz[24*KiB/2]);slots.IssueD<Columns,true>(d);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(MapCubeFlag(chunk,0));
        slots.IssueE<Columns>(nz[8*KiB/2],0);
        // E shares B0 with the following identity product; retire E first.
        AscendC::SetFlag<AscendC::HardEvent::M_S>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_S>(static_cast<event_t>(e.input));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapVecFlag(chunk,0));
        LoadProjectState128<Columns>(nz[56*KiB/2],r);
        MapDot128<128,false,true,false,true,bfloat16_t,Columns>(nz[128*KiB/2],nz[56*KiB/2],aa[32*KiB/2],bb,cc[64*KiB/4],state,e);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapVecFlag(chunk,1));
        LoadProjectFactor32<Columns>(nz[120*KiB/2],dbf);
        MapDot128<32,true,false,true,true,bfloat16_t,Columns>(nz[88*KiB/2],nz[120*KiB/2],aa[32*KiB/2],bb,cc[64*KiB/4],state,e);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(MapCubeFlag(chunk,1));
        // Y/D-ready precedes this state FIX. It cannot protect the next
        // iteration's MTE2 state read, unlike the original consumer's late Y.
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(stateWritten));
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(stateWritten));
        LoadProjectFactor32<Columns>(nz[120*KiB/2],corr);slots.GmToL1Ready();
        BulkRight<32,Columns>(bb[40*KiB/2],nz[120*KiB/2]);
        slots.IssueOutput<Columns>(nz[16*KiB/2],out[(uint64_t(chunk)*32*heads+head)*128+band*Columns],heads*128,0,chunk);
        if constexpr(Pool) {
            // Both AIV U/gamma reads precede Y/D-ready, and all AIC record
            // loads precede this MTE2->Scalar retirement. O now uses L1/L0.
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
            for(uint32_t l=0;l<2;++l)AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flagBase,2*heads*Bands,slot,2*ordinal+l),int32_t(chunk/PcSlots+1));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
#elif defined(__DAV_C220_VEC__)
        GM_ADDR metaBase=Pool?workspace+uint64_t(head)*RankPool::HeadBytes+PcSlots*RankPool::SlotBytes+slot*PcMetadataBytes:
            factors+uint64_t(job)*29*KiB+28*KiB;
        AscendC::GlobalTensor<float> mg;mg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(metaBase));
        AscendC::DataCopy(rounded,state[lane*StateHalf],StateHalf);
        AscendC::DataCopyParams stateRows{64,uint16_t(Columns/8),uint16_t((128-Columns)/8),0};
        if constexpr(Columns==128)AscendC::DataCopy(other,bias[lane*8192],8192);
        else AscendC::DataCopy(other,bias[lane*64*128+band*Columns],stateRows);
        AscendC::DataCopy(gamma,mg[32+lane*64],64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        PrepareScaledState64<Columns>(rounded,gamma,hh,rows);
        AscendC::Add(hh,hh,other,StateHalf);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,hh,AscendC::RoundMode::CAST_RINT,StateHalf);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(r[lane*StateHalf],rounded,StateHalf);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(MapVecFlag(chunk,0));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapCubeFlag(chunk,0));
        AscendC::DataCopy(hh,d[lane*YHalf],YHalf);
        AscendC::DataCopyParams valueRows{16,uint16_t(Columns/8),uint16_t((128-Columns)/8),0};
        if constexpr(Columns==128)AscendC::DataCopy(other,u[lane*2048],2048);
        else AscendC::DataCopy(other,u[lane*16*128+band*Columns],valueRows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Cast(rounded,hh,AscendC::RoundMode::CAST_RINT,YHalf);
        AscendC::PipeBarrier<PIPE_V>(); // D must be read before hh is overwritten by Y.
        AscendC::Sub(hh,other,hh,YHalf);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded[YHalf],hh,AscendC::RoundMode::CAST_RINT,YHalf);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(dbf[lane*YHalf],rounded,YHalf);AscendC::DataCopy(corr[lane*YHalf],rounded[YHalf],YHalf);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(MapVecFlag(chunk,1));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapCubeFlag(chunk,1));
        if(cfg->exportState && chunk+1==chunks) {
            AscendC::DataCopy(rounded,state[lane*StateHalf],StateHalf);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(hh,rounded,AscendC::RoundMode::CAST_NONE,StateHalf);
            AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final+uint64_t(head)*65536));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyParams outputRows{64,uint16_t(Columns/8),0,uint16_t((128-Columns)/8)};
            if constexpr(Columns==128)AscendC::DataCopy(fg[lane*8192],hh,8192);
            else AscendC::DataCopy(fg[lane*64*128+band*Columns],hh,outputRows);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C220_CUBE__)
    slots.EndTask();slots.Release();e.Release<true>(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(stateWritten);
    if constexpr(Pool)pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);
#endif
}
}
