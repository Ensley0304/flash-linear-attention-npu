// Private complete two-head interleaving. All factors, Y, H and O stay online.
#pragma once
#include "chunk_kda_fwd_32_native_resident.h"
#ifndef KDA_NATIVE_PAIR_WAVEFRONT
#define KDA_NATIVE_PAIR_WAVEFRONT false
#endif
namespace KdaForward::Arch22::Chunk32::NativePair {
using namespace NativeResident;
__aicore__ inline uint32_t HOffset(uint32_t local,uint32_t parity){return (80*KiB+(local*2+parity)*128*Columns*2)/2;}
__aicore__ inline uint32_t StateCOffset(uint32_t local){return (64*KiB+(Columns==64?local*32*KiB:0))/4;}
__aicore__ inline void InitializePair(GM_ADDR workspace,uint32_t heads){
#if defined(__DAV_C220_VEC__)
    const uint32_t group=Repair::Group(),lane=AscendC::GetSubBlockIdx(),producers=20-heads*Bands/2;
    if(group>=producers){
        GM_ADDR flags=workspace+Flags(heads);
        for(uint32_t local=0;local<2;++local){
            const uint32_t ordinal=group-producers,band=ordinal%Bands,head=2*(ordinal/Bands)+local,index=2*head*Bands+2*band+lane;
            for(uint32_t slot=0;slot<4;++slot){
                AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*heads*Bands,slot,index),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*heads*Bands,slot,index),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*heads*Bands,slot,index),0);
                if(lane==0 && band==0)AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,heads,head,slot),0);
            }
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if(group==0){
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto x=ub.Get<bfloat16_t>();AscendC::Duplicate(x,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        AscendC::DataCopy(gm[lane*8192],x,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
}
#if defined(__DAV_C220_CUBE__)
struct PairCube {
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    AscendC::LocalTensor<bfloat16_t> nz,aa,bb;AscendC::LocalTensor<float> cc;
    MapEvents e;AscendC::TEventID localRead,localWrite,readsRetired;
    __aicore__ inline void Init(AscendC::TPipe& pipe,GM_ADDR workspace,uint32_t heads){
        pipe.InitBuffer(l1,80*KiB+4*128*Columns*2);pipe.InitBuffer(l0a,64*KiB);pipe.InitBuffer(l0b,56*KiB);pipe.InitBuffer(l0c,128*KiB);
        nz=l1.Get<bfloat16_t>();aa=l0a.Get<bfloat16_t>();bb=l0b.Get<bfloat16_t>();cc=l0c.Get<float>();
        e.Init(pipe);localRead=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE1>();localWrite=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE2>();readsRetired=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
        AscendC::GlobalTensor<bfloat16_t> zero;zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        LoadProjectState128(nz[48*KiB/2],zero);
    }
    __aicore__ inline void GmReady(){AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));}
    __aicore__ inline void InputReady(){AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));}
    __aicore__ inline void ResultReady(){AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));}
    __aicore__ inline void FixRetired(){AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));}
    __aicore__ inline void InputsRetired(){AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));}
    __aicore__ inline void LocalFixRetired(){
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
    }
    template<uint32_t Heads>
    __aicore__ inline void Project(GM_ADDR workspace,uint32_t head,uint32_t local,uint32_t band,uint32_t chunk,uint32_t flagOrdinal=0xffffffffU){
        const uint32_t slot=chunk%4,epoch=chunk/4+1,ordinal=flagOrdinal==0xffffffffU?2*chunk+local:flagOrdinal;
        GM_ADDR flags=workspace+Flags(Heads);GM_ADDR scratch=workspace+Scratch(Heads)+(head*Bands+band)*RecordBytes;
        AscendC::GlobalTensor<bfloat16_t> rec,dbf;AscendC::GlobalTensor<float> df;
        rec.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+uint64_t(head)*HeadBytes+slot*RecordBytes));
        dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
        PcWaitEpoch(PcFactorEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands),epoch);
        LoadProjectFactor32(nz,rec[KplusP/2]);LoadProjectFactor32(nz[8*KiB/2],rec[QplusP/2]);GmReady();
        BulkLeft<32,128>(aa,nz);BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[HOffset(local,chunk&1U)]);InputReady();
        // Another head's D shares this C slot; its GM FIX must really retire.
        FixRetired();
        AscendC::MmadParams mm{};mm.m=32;mm.n=Columns;mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);ResultReady();
        auto p=AscendC::FixpipeParamsV220(Columns,32,32,Columns,false);
        if constexpr(KDA_D_BRIDGE_BF16){p.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(dbf,cc[32*KiB/4],p);}
        else {p.quantPre=QuantMode_t::NoQuant;AscendC::Fixpipe<float,float,ProjectNdOutput>(df,cc[32*KiB/4],p);}
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(MapCubeFlag(ordinal,0));
        AscendC::Mmad(cc[local*32*Columns],aa[8*KiB/2],bb,mm);
        // Two V64 states fit simultaneously. Reuse the projected H already
        // in L0B, rather than loading it again during the head's finalize.
        if constexpr(Columns==64)Gamma<Heads,false>(workspace,head,local,chunk);
        InputsRetired(); // next head is allowed to overwrite L0A/B
    }
    template<uint32_t Heads,bool ReloadH>
    __aicore__ inline void Gamma(GM_ADDR workspace,uint32_t head,uint32_t local,uint32_t chunk){
        const uint32_t slot=chunk%4,epoch=chunk/4+1;
        AscendC::GlobalTensor<bfloat16_t> rec;rec.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+uint64_t(head)*HeadBytes+slot*RecordBytes));
        PcWaitEpoch(GammaEpoch(workspace,Heads,head,slot),epoch);
        AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],rec[State/2],diag);GmReady();
        BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
        if constexpr(ReloadH)BulkRight<128,Columns>(bb,nz[HOffset(local,chunk&1U)]);
        InputReady();AscendC::MmadParams mm{};mm.m=128;mm.n=Columns;mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc[StateCOffset(local)],aa[32*KiB/2],bb,mm);
    }
    template<uint32_t Heads,uint32_t Consumers=Heads*Bands/2,bool TransferState=false>
    __aicore__ inline void Finish(GM_ADDR workspace,GM_ADDR output,uint32_t head,uint32_t local,uint32_t band,uint32_t chunk,bool exportState,uint32_t flagOrdinal=0xffffffffU){
        const uint32_t slot=chunk%4,epoch=chunk/4+1,ordinal=flagOrdinal==0xffffffffU?2*chunk+local:flagOrdinal,owner=((chunk*Heads+head)/(20-Consumers))&1U;
        GM_ADDR flags=workspace+Flags(Heads);GM_ADDR scratch=workspace+Scratch(Heads)+(head*Bands+band)*RecordBytes;
        AscendC::GlobalTensor<bfloat16_t> rec,corr,state,out;
        rec.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+uint64_t(head)*HeadBytes+slot*RecordBytes));
        corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
        if constexpr(Columns==128)Gamma<Heads,true>(workspace,head,local,chunk);
        AscendC::MmadParams mm{};mm.n=Columns;
        PcWaitEpoch(PcSolveEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands+owner),epoch);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapVecFlag(ordinal,0));
        LoadProjectFactor32(nz[16*KiB/2],rec[KresP/2]);LoadProjectFactor32<Columns>(nz[32*KiB/2],corr);
        AscendC::Nd2NzParams ma{};ma.ndNum=1;ma.nValue=32;ma.dValue=32;ma.srcDValue=32;ma.dstNzNStride=1;ma.dstNzC0Stride=32;
        AscendC::DataCopy(nz[24*KiB/2],rec[MA/2],ma);AscendC::DataCopy(nz[26*KiB/2],rec[MA/2+1024],ma);GmReady();
        BulkDeltaLeft(aa[16*KiB/2],nz[16*KiB/2]);BulkLeft<32,32>(aa[24*KiB/2],nz[24*KiB/2]);BulkLeft<32,32>(aa[26*KiB/2],nz[26*KiB/2]);BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);InputReady();
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
        for(uint32_t lane=0;lane<2;++lane)AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands+2*band+lane),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        FixRetired();mm.m=32;mm.k=32;mm.cmatrixInitVal=true;AscendC::Mmad(cc[32*KiB/4],aa[24*KiB/2],bb[32*KiB/2],mm);ResultReady();
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
        auto y=AscendC::FixpipeParamsV220(Columns,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2],cc[32*KiB/4],y);LocalFixRetired();
        BulkRight<32,Columns>(bb[40*KiB/2],nz[40*KiB/2]);InputReady();
        mm.m=128;mm.cmatrixInitVal=false;AscendC::Mmad(cc[StateCOffset(local)],aa[16*KiB/2],bb[40*KiB/2],mm);
        mm.m=32;AscendC::Mmad(cc[local*32*Columns],aa[26*KiB/2],bb[40*KiB/2],mm);ResultReady();
        auto h=AscendC::FixpipeParamsV220(Columns,128,128,128,false);h.quantPre=QuantMode_t::F322BF16;
        if constexpr(!TransferState)AscendC::Fixpipe<bfloat16_t,float,AscendC::CFG_NZ>(nz[HOffset(local,1-(chunk&1U))],cc[StateCOffset(local)],h);
        if(exportState || TransferState){auto hg=h;hg.dstStride=Columns;AscendC::Fixpipe<bfloat16_t,float,DeltaNdOutput>(state,cc[StateCOffset(local)],hg);}
        auto o=AscendC::FixpipeParamsV220(Columns,32,32,Heads*128,false);o.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(out[(uint64_t(chunk)*32*Heads+head)*128+band*Columns],cc[local*32*Columns],o);
        LocalFixRetired();FixRetired();InputsRetired();
        if(exportState)AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(5);
    }
    __aicore__ inline void Release(AscendC::TPipe& pipe){e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(localRead);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(localWrite);pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);}
};
#endif
template<uint32_t Heads>
__aicore__ inline void ConsumePair(GM_ADDR v,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config){
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const uint32_t group=Repair::Group()-(20-Heads*Bands/2),band=group%Bands,first=2*(group/Bands),chunks=uint32_t(cfg->chunks);
    AscendC::TPipe pipe;
#if defined(__DAV_C220_CUBE__)
    PairCube cube;cube.Init(pipe,workspace,Heads);
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,80*KiB);
    auto hh=ub.GetWithOffset<float>(64*Columns,0),d=ub.GetWithOffset<float>(16*Columns,32*KiB),work=ub.GetWithOffset<float>(16*Columns,40*KiB);
    auto values=ub.GetWithOffset<bfloat16_t>(16*Columns,48*KiB),roundedCorr=ub.GetWithOffset<bfloat16_t>(16*Columns,52*KiB),dinput=ub.GetWithOffset<bfloat16_t>(16*Columns,56*KiB),roundedState=ub.GetWithOffset<bfloat16_t>(64*Columns,64*KiB);
    auto beta=ub.GetWithOffset<float>(16,60*KiB),rows=ub.GetWithOffset<float>(128,61*KiB);
    AscendC::GlobalTensor<bfloat16_t> vg;vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
#endif
    for(uint32_t local=0;local<2;++local){
        const uint32_t head=first+local;AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(Heads)+(head*Bands+band)*RecordBytes+State));
#if defined(__DAV_C220_CUBE__)
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(4);LoadProjectState128<Columns>(cube.nz[HOffset(local,0)],state);
#elif defined(__DAV_C220_VEC__)
        if(cfg->hasInitial){AscendC::GlobalTensor<float> ig;ig.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initial+head*64*KiB));AscendC::DataCopyParams cp{64,uint16_t(Columns/8),uint16_t((128-Columns)/8),0};AscendC::DataCopy(hh,ig[lane*8192+band*Columns],cp);AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::Cast(roundedState,hh,AscendC::RoundMode::CAST_RINT,64*Columns);}
        else AscendC::Duplicate(roundedState,static_cast<bfloat16_t>(0),64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::DataCopy(state[lane*64*Columns],roundedState,64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(4);
#endif
    }
#if defined(__DAV_C220_CUBE__)
    if constexpr(KDA_NATIVE_PAIR_WAVEFRONT)for(uint32_t local=0;local<2;++local)cube.Project<Heads>(workspace,first+local,local,band,0);
#endif
    for(uint32_t chunk=0;chunk<chunks;++chunk){
#if defined(__DAV_C220_CUBE__)
        if constexpr(KDA_NATIVE_PAIR_WAVEFRONT){
            for(uint32_t local=0;local<2;++local){
                cube.Finish<Heads>(workspace,output,first+local,local,band,chunk,cfg->exportState && chunk+1==chunks);
                if(chunk+1<chunks)cube.Project<Heads>(workspace,first+local,local,band,chunk+1);
            }
        }else{
            for(uint32_t local=0;local<2;++local)cube.Project<Heads>(workspace,first+local,local,band,chunk);
            for(uint32_t local=0;local<2;++local)cube.Finish<Heads>(workspace,output,first+local,local,band,chunk,cfg->exportState && chunk+1==chunks);
        }
#elif defined(__DAV_C220_VEC__)
        for(uint32_t local=0;local<2;++local){
            const uint32_t head=first+local,slot=chunk%4,epoch=chunk/4+1,ordinal=2*chunk+local;
            GM_ADDR scratch=workspace+Scratch(Heads)+(head*Bands+band)*RecordBytes;GM_ADDR flags=workspace+Flags(Heads);
            PcWaitEpoch(PcFactorEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands),epoch);
            AscendC::GlobalTensor<float> meta,df;AscendC::GlobalTensor<bfloat16_t> dbf,corr,state;
            meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace+uint64_t(head)*HeadBytes+4*RecordBytes+slot*PcMetadataBytes));df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
            dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));
            AscendC::DataCopy(beta,meta[lane*16],16);
            for(uint32_t row=0;row<16;++row)AscendC::DataCopy(values[row*Columns],vg[(uint64_t(chunk*32+lane*16+row)*Heads+head)*128+band*Columns],Columns);
            AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapCubeFlag(ordinal,0));
            if constexpr(KDA_D_BRIDGE_BF16){AscendC::DataCopy(dinput,dbf[lane*16*Columns],16*Columns);AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::Cast(d,dinput,AscendC::RoundMode::CAST_NONE,16*Columns);AscendC::PipeBarrier<PIPE_V>();}
            else AscendC::DataCopy(d,df[lane*16*Columns],16*Columns);
            if constexpr(Columns==128)CorrectValues16Batch128(values,d,beta,work,rows,roundedCorr);else CorrectValues16Batch64(values,d,beta,work,rows,roundedCorr);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::DataCopy(corr[lane*16*Columns],roundedCorr,16*Columns);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(MapVecFlag(ordinal,0));
            if(cfg->exportState && chunk+1==chunks){
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(5);AscendC::DataCopy(roundedState,state[lane*64*Columns],64*Columns);AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::Cast(hh,roundedState,AscendC::RoundMode::CAST_NONE,64*Columns);AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final+head*64*KiB));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::DataCopyParams cp{64,uint16_t(Columns/8),0,uint16_t((128-Columns)/8)};AscendC::DataCopy(fg[lane*8192+band*Columns],hh,cp);AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            }
        }
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C220_CUBE__)
    cube.Release(pipe);
#endif
}
__aicore__ inline void RunPair(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config){
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const uint32_t heads=uint32_t(cfg->heads);
    InitializePair(workspace,heads);AscendC::SyncAll<false>();
    if(Repair::Group()<20-heads*Bands/2){
        if(heads==4)Produce<4,20-2*Bands,2*Bands>(q,k,v,g,beta,alog,dt,workspace,uint32_t(cfg->chunks));
        else Produce<8,20-4*Bands,4*Bands>(q,k,v,g,beta,alog,dt,workspace,uint32_t(cfg->chunks));
    }else{
        if(heads==4)ConsumePair<4>(v,initial,workspace,output,final,config);
        else ConsumePair<8>(v,initial,workspace,output,final,config);
    }
}
}
