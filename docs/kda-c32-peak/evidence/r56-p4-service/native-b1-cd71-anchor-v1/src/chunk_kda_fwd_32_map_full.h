// Private complete online state-map prototype. No public router includes this.
#pragma once
#include "chunk_kda_fwd_32_repair_prepare.h"
#include "chunk_kda_fwd_32_state_map.h"
#include "chunk_kda_fwd_32_slots.h"
#ifndef KDA_MAP_MATRIX_ADD
#define KDA_MAP_MATRIX_ADD false
#endif
#ifndef KDA_MAP_RANK_UPDATE
#define KDA_MAP_RANK_UPDATE false
#endif
static_assert(!(KDA_MAP_MATRIX_ADD && KDA_MAP_RANK_UPDATE));
namespace KdaForward::Arch22::Chunk32::StateMapFull {
struct Config {uint64_t heads,chunks,dual,hasInitial,exportState,reserved;};
static_assert(offsetof(Config,heads)==offsetof(Repair::Config,heads));
static_assert(offsetof(Config,chunks)==offsetof(Repair::Config,chunks));
constexpr uint32_t Groups=20;
constexpr uint64_t ScratchOffset=Repair::PrepareBytes;
constexpr uint64_t IdentityOffset=ScratchOffset+Groups*RecordBytes;
constexpr uint64_t ProductsOffset=IdentityOffset+((KDA_MAP_MATRIX_ADD||KDA_MAP_RANK_UPDATE)?32*KiB:0);
template<bool Dual> struct Product {
    static constexpr uint32_t F=0,Low=32*KiB,B=KDA_MAP_RANK_UPDATE?0:(Dual?64:32)*KiB,W=B+(KDA_MAP_MATRIX_ADD?32:64)*KiB,U=W+8*KiB,NegK=U+16*KiB,Bytes=NegK+(KDA_MAP_RANK_UPDATE?8*KiB:0);
};
__aicore__ inline void InitIdentity(GM_ADDR workspace) {
#if defined(__DAV_C220_VEC__)
    if(Repair::Group()!=0)return;
    const uint32_t lane=AscendC::GetSubBlockIdx();AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
    auto x=ub.Get<bfloat16_t>();AscendC::Duplicate(x,static_cast<bfloat16_t>(0),8192);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for(uint32_t r=0;r<64;++r)x.SetValue(r*128+lane*64+r,static_cast<bfloat16_t>(1));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+IdentityOffset));
    AscendC::DataCopy(gm[lane*8192],x,8192);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#endif
}
__aicore__ inline uint32_t GenV(uint32_t n,uint32_t s) {return ((n*3+s)/15)&1U;}
__aicore__ inline uint32_t GenC(uint32_t n,uint32_t s) {return 2+(((n*2+s)/15)&1U);}

#if defined(__DAV_C220_CUBE__)
template<bool Bf16>
__aicore__ inline void SmallProduct(AscendC::LocalTensor<bfloat16_t> m,
    AscendC::LocalTensor<bfloat16_t> right,AscendC::LocalTensor<bfloat16_t> a,
    AscendC::LocalTensor<bfloat16_t> b,AscendC::LocalTensor<float> c,
    GM_ADDR output,MapEvents& e)
{
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
    BulkLeft<32,32>(a,m);BulkRight<32,128>(b,right);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
    AscendC::MmadParams mm{};mm.m=32;mm.n=128;mm.k=32;mm.cmatrixInitVal=true;AscendC::Mmad(c,a,b,mm);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));
    AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
    auto fp=AscendC::FixpipeParamsV220(128,32,32,128,false);
    if constexpr(Bf16) {
        AscendC::GlobalTensor<bfloat16_t> out;out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
        fp.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(out,c,fp);
    } else {
        AscendC::GlobalTensor<float> out;out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
        fp.quantPre=QuantMode_t::NoQuant;AscendC::Fixpipe<float,float,ProjectNdOutput>(out,c,fp);
    }
    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
}
#endif

template<bool Dual>
__aicore__ inline void Generate(GM_ADDR factors,GM_ADDR values,GM_ADDR workspace,GM_ADDR config)
{
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t group=Repair::Group(),heads=uint32_t(cfg->heads),jobs=uint32_t(cfg->chunks)*heads;
    GM_ADDR scratch=workspace+ScratchOffset+group*RecordBytes;
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> f,v,rec,prod;
    v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(values));rec.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch));
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,48*KiB);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,64*KiB);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents e;e.Init(pipe);
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,132*KiB);
    auto ff=ub.GetWithOffset<float>(8192,0),zero=ub.GetWithOffset<float>(8192,32*KiB);
    auto residual=ub.GetWithOffset<float>(8192,64*KiB),meta=ub.GetWithOffset<float>(160,128*KiB);
    auto hi=ub.GetWithOffset<bfloat16_t>(8192,96*KiB),lo=ub.GetWithOffset<bfloat16_t>(8192,112*KiB);
#endif
    uint32_t ordinal=0;
    for(uint32_t job=group;job<jobs;job+=Groups,++ordinal) {
        const uint32_t head=job%heads,chunk=job/heads;
        GM_ADDR out=workspace+ProductsOffset+uint64_t(job)*Product<Dual>::Bytes;
        f.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(factors+uint64_t(job)*29*KiB));
        prod.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));
        AscendC::GlobalTensor<float> u,ftemp,bias;
        u.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out+Product<Dual>::U));
        ftemp.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+Delta));
        bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out+Product<Dual>::B));
#if defined(__DAV_C220_CUBE__)
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(GenV(ordinal,0));
        AscendC::Nd2NzParams m{};m.ndNum=1;m.nValue=32;m.dValue=32;m.srcDValue=32;m.dstNzNStride=1;m.dstNzC0Stride=32;
        AscendC::DataCopy(nz[24*KiB/2],f[24*KiB/2],m);
        LoadProjectFactor32(nz,rec[D/2]);LoadProjectFactor32(nz[8*KiB/2],rec[Ccorr/2]);
        LoadProjectFactor32(nz[16*KiB/2],f[16*KiB/2]);
        SmallProduct<true>(nz[24*KiB/2],nz,aa,bb,cc,out+Product<Dual>::W,e);
        SmallProduct<false>(nz[24*KiB/2],nz[8*KiB/2],aa,bb,cc,out+Product<Dual>::U,e);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(GenC(ordinal,0));
        if constexpr(!KDA_MAP_RANK_UPDATE) {
            LoadProjectFactor32(nz[32*KiB/2],prod[Product<Dual>::W/2]);
            MapDot128<32,true>(nz[16*KiB/2],nz[32*KiB/2],aa,bb,cc,ftemp,e);
            AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(GenC(ordinal,1));
        }
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(GenV(ordinal,1));
        LoadProjectFactor32(nz[40*KiB/2],rec[Ccorr/2]);
        if constexpr(KDA_MAP_MATRIX_ADD) {
            AscendC::GlobalTensor<bfloat16_t> b16;b16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out+Product<Dual>::B));
            MapDot128<32,true>(nz[16*KiB/2],nz[40*KiB/2],aa,bb,cc,b16,e);
        } else MapDot128<32,true>(nz[16*KiB/2],nz[40*KiB/2],aa,bb,cc,bias,e);
        if constexpr(KDA_MAP_RANK_UPDATE)AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(GenC(ordinal,1));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(GenV(ordinal,2));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
#elif defined(__DAV_C220_VEC__)
        AscendC::GlobalTensor<float> mg;mg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(factors+uint64_t(job)*29*KiB+28*KiB));
        AscendC::DataCopy(meta,mg,160);AscendC::DataCopy(hi,f[8*KiB/2+lane*2048],2048);
        AscendC::DataCopyParams rows{16,8,static_cast<uint16_t>((heads-1)*8),0};
        AscendC::DataCopy(lo,v[((uint64_t(chunk)*32+lane*16)*heads+head)*128],rows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        WuBeta16(hi,meta[lane*16],ff,residual,hi[2048]);WuBeta16(lo,meta[lane*16],ff,residual,lo[2048]);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(rec[D/2+lane*2048],hi[2048],2048);AscendC::DataCopy(rec[Ccorr/2+lane*2048],lo[2048],2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        if constexpr(KDA_MAP_RANK_UPDATE) {
            AscendC::DataCopy(hi,f[16*KiB/2+lane*2048],2048);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(ff,hi,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(ff,ff,-1.0f,2048);AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(hi,ff,AscendC::RoundMode::CAST_RINT,2048);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(prod[Product<Dual>::NegK/2+lane*2048],hi,2048);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(GenV(ordinal,0));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(GenC(ordinal,0));
        AscendC::DataCopy(ff,u[lane*2048],2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Cast(hi,ff,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(rec[Ccorr/2+lane*2048],hi,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(GenV(ordinal,1));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(GenC(ordinal,1));
        if constexpr(!KDA_MAP_RANK_UPDATE) {
        AscendC::DataCopy(ff,ftemp[lane*8192],8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Duplicate(zero,0.0f,8192);AscendC::PipeBarrier<PIPE_V>();AscendC::Sub(ff,zero,ff,8192);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for(uint32_t r=0;r<64;++r) {const uint32_t i=r*128+lane*64+r;ff.SetValue(i,ff.GetValue(i)+meta.GetValue(32+lane*64+r));}
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::Cast(hi,ff,AscendC::RoundMode::CAST_RINT,8192);AscendC::PipeBarrier<PIPE_V>();
        if constexpr(Dual) {
            AscendC::Cast(residual,hi,AscendC::RoundMode::CAST_NONE,8192);AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(residual,ff,residual,8192);AscendC::PipeBarrier<PIPE_V>();AscendC::Cast(lo,residual,AscendC::RoundMode::CAST_RINT,8192);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(prod[lane*8192],hi,8192);
        if constexpr(Dual)AscendC::DataCopy(prod[Product<Dual>::Low/2+lane*8192],lo,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(GenV(ordinal,2));
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C220_CUBE__)
    e.Release(pipe);
#endif
}

template<bool Dual>
__aicore__ inline void Consume(GM_ADDR factors,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config)
{
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t head=Repair::Group(),heads=uint32_t(cfg->heads),chunks=uint32_t(cfg->chunks);
    if(head>=heads)return;
    GM_ADDR scratch=workspace+ScratchOffset+head*RecordBytes;
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> state,corr,f,prod,out;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    AscendC::GlobalTensor<float> hproduct,d,bias,u;
    hproduct.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+Delta));d.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,KDA_MAP_MATRIX_ADD?192*KiB:128*KiB);pipe.InitBuffer(l0a,64*KiB);pipe.InitBuffer(l0b,SlotsL0BBytes);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    // TPipe reserves M_MTE1 IDs 0..2 on arch2201; slots consumes 3..7.
    // The additional state matmul retires through M_S, not a ninth M_MTE1.
    MapEvents e;e.Init<true>(pipe);ConsumerL0Slots slots;slots.Init(aa,bb,cc);slots.BeginTask();
    AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(4);
    if constexpr(KDA_MAP_MATRIX_ADD) {
        AscendC::GlobalTensor<bfloat16_t> ident;ident.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+IdentityOffset));
        LoadProjectState128(nz[128*KiB/2],ident);
    }
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,80*KiB);
    auto hh=ub.GetWithOffset<float>(8192,0),other=ub.GetWithOffset<float>(8192,32*KiB);
    auto rounded=ub.GetWithOffset<bfloat16_t>(8192,64*KiB);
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
        GM_ADDR pbase=workspace+ProductsOffset+uint64_t(job)*Product<Dual>::Bytes;
        prod.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pbase));
        f.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(factors+uint64_t(job)*29*KiB));
        bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pbase+Product<Dual>::B));
        u.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pbase+Product<Dual>::U));
#if defined(__DAV_C220_CUBE__)
        LoadProjectState128(nz[24*KiB/2],state);LoadProjectState128(nz[56*KiB/2],prod);
        if constexpr(Dual)LoadProjectState128(nz[88*KiB/2],prod[Product<Dual>::Low/2]);
        LoadProjectFactor32(nz,prod[Product<Dual>::W/2]);LoadProjectFactor32(nz[8*KiB/2],f);
        AscendC::Nd2NzParams m{};m.ndNum=1;m.nValue=32;m.dValue=32;m.srcDValue=32;m.dstNzNStride=1;m.dstNzC0Stride=32;
        AscendC::DataCopy(nz[16*KiB/2],f[26*KiB/2],m);
        if constexpr(KDA_MAP_MATRIX_ADD) {
            AscendC::GlobalTensor<bfloat16_t> b16;b16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pbase+Product<Dual>::B));
            LoadProjectState128(nz[160*KiB/2],b16);
            MapDot128<128,false,true,false,true>(nz[128*KiB/2],nz[160*KiB/2],aa[32*KiB/2],bb,cc[64*KiB/4],hproduct,e);
            if constexpr(Dual) {
                MapDot128<128,false,false,false,true>(nz[56*KiB/2],nz[24*KiB/2],aa[32*KiB/2],bb,cc[64*KiB/4],hproduct,e);
                MapDot128<128,false,false,true,true>(nz[88*KiB/2],nz[24*KiB/2],aa[32*KiB/2],bb,cc[64*KiB/4],state,e);
            } else MapDot128<128,false,false,true,true>(nz[56*KiB/2],nz[24*KiB/2],aa[32*KiB/2],bb,cc[64*KiB/4],state,e);
        } else if constexpr(Dual) {
            MapDot128<128,false,true,false,true>(nz[56*KiB/2],nz[24*KiB/2],aa[32*KiB/2],bb,cc[64*KiB/4],hproduct,e);
            MapDot128<128,false,false,true,true>(nz[88*KiB/2],nz[24*KiB/2],aa[32*KiB/2],bb,cc[64*KiB/4],hproduct,e);
        } else MapDot128<128,false,true,true,true>(nz[56*KiB/2],nz[24*KiB/2],aa[32*KiB/2],bb,cc[64*KiB/4],hproduct,e);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(MapCubeFlag(chunk,0));
        slots.LoadD<128>(nz,nz[24*KiB/2]);slots.IssueD<128,true>(d);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(MapCubeFlag(chunk,1));
        slots.IssueE<128>(nz[8*KiB/2],0);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>((chunk/15)&1U);
        LoadProjectFactor32(nz[120*KiB/2],corr);slots.GmToL1Ready();
        BulkRight<32,128>(bb[40*KiB/2],nz[120*KiB/2]);
        slots.IssueOutput<128>(nz[16*KiB/2],out[(uint64_t(chunk)*32*heads+head)*128],heads*128,0,chunk);
#elif defined(__DAV_C220_VEC__)
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapCubeFlag(chunk,0));
        if constexpr(!KDA_MAP_MATRIX_ADD) {
            AscendC::DataCopy(hh,hproduct[lane*8192],8192);AscendC::DataCopy(other,bias[lane*8192],8192);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Add(hh,hh,other,8192);AscendC::PipeBarrier<PIPE_V>();AscendC::Cast(rounded,hh,AscendC::RoundMode::CAST_RINT,8192);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(state[lane*8192],rounded,8192);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
        if(cfg->exportState && chunk+1==chunks) {
            if constexpr(KDA_MAP_MATRIX_ADD) {
                AscendC::DataCopy(rounded,state[lane*8192],8192);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            }
            AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final+uint64_t(head)*65536));
            AscendC::Cast(hh,rounded,AscendC::RoundMode::CAST_NONE,8192);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(fg[lane*8192],hh,8192);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapCubeFlag(chunk,1));
        AscendC::DataCopy(hh,d[lane*2048],2048);AscendC::DataCopy(other,u[lane*2048],2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Sub(hh,other,hh,2048);AscendC::PipeBarrier<PIPE_V>();AscendC::Cast(rounded,hh,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(corr[lane*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>((chunk/15)&1U);
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C220_CUBE__)
    slots.EndTask();slots.Release();e.Release<true>(pipe);
#endif
}
}
