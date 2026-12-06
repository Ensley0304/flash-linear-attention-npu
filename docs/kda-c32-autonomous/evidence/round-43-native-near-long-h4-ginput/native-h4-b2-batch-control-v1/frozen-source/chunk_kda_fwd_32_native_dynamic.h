// Private complete online dynamic head schedule; BF16 state crosses groups via GM.
#pragma once
#include "chunk_kda_fwd_32_native_pair.h"
#ifndef KDA_NATIVE_DYNAMIC_CONSUMERS
#define KDA_NATIVE_DYNAMIC_CONSUMERS 6
#endif
#ifndef KDA_NATIVE_DYNAMIC_OPPORTUNISTIC
#define KDA_NATIVE_DYNAMIC_OPPORTUNISTIC false
#endif
namespace KdaForward::Arch22::Chunk32::NativeDynamic {
using namespace NativePair;
constexpr uint32_t Consumers=KDA_NATIVE_DYNAMIC_CONSUMERS,Producers=20-Consumers;
__aicore__ inline __gm__ int32_t* HReady(GM_ADDR workspace,uint32_t heads,uint32_t logical){
    return reinterpret_cast<__gm__ int32_t*>(workspace+Identity(heads)+32*KiB+logical*128);
}
#if defined(__DAV_C220_CUBE__)
template<uint32_t Heads>
__aicore__ inline void ProjectJob(PairCube& cube,GM_ADDR workspace,uint32_t group,uint32_t n,uint32_t sequences,const __gm__ int64_t* boundaries){
    const uint32_t job=group+Consumers*n,logical=job%(Heads*Bands),head=logical/Bands,band=logical%Bands,chunk=job/(Heads*Bands);
    PcWaitEpoch(HReady(workspace,Heads,logical),chunk);
    bool reset=false;for(uint32_t seq=1;seq<sequences;++seq)reset|=chunk==uint32_t(boundaries[seq]/32);
    if(reset)AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(4);
    AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(Heads)+logical*RecordBytes+State));
    LoadProjectState128<Columns>(cube.nz[HOffset(n&1U,chunk&1U)],state);
    cube.Project<Heads>(workspace,head,n&1U,band,chunk,n);
}
template<uint32_t Heads>
__aicore__ inline bool CanProject(GM_ADDR workspace,uint32_t group,uint32_t n,uint32_t sequences,const __gm__ int64_t* boundaries){
    const uint32_t job=group+Consumers*n,logical=job%(Heads*Bands),head=logical/Bands,chunk=job/(Heads*Bands),slot=chunk%4,epoch=chunk/4+1;
    // A boundary requires an AIV reset. Do not block ahead of this group's
    // current auxiliary-state export, whose acknowledgement that AIV awaits.
    for(uint32_t seq=1;seq<sequences;++seq)if(chunk==uint32_t(boundaries[seq]/32))return false;
    return AscendC::ReadGmBypassDCache<int32_t>(HReady(workspace,Heads,logical))>=int32_t(chunk)
        && AscendC::ReadGmBypassDCache<int32_t>(PcFactorEpochPtr(workspace+Flags(Heads),2*Heads*Bands,slot,2*head*Bands))>=int32_t(epoch)
        && AscendC::ReadGmBypassDCache<int32_t>(GammaEpoch(workspace,Heads,head,slot))>=int32_t(epoch);
}
#endif
// Initialization is assigned by logical head, independently of the later roles.
// Every state/epoch has exactly one pair of AIV writers before global SyncAll.
template<uint32_t Heads>
__aicore__ inline void InitializeDynamic(GM_ADDR initial,GM_ADDR workspace,GM_ADDR config){
    static_assert(Consumers>0 && Consumers<Heads*Bands);
#if defined(__DAV_C220_VEC__)
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t group=Repair::Group(),lane=AscendC::GetSubBlockIdx();
    if(group<Heads*Bands){
        const uint32_t head=group/Bands,band=group%Bands,index=2*group+lane;
        GM_ADDR flags=workspace+Flags(Heads);
        for(uint32_t slot=0;slot<4;++slot){
            AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Heads*Bands,slot,index),0);
            AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*Heads*Bands,slot,index),0);
            AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Heads*Bands,slot,index),0);
            if(lane==0 && band==0)AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,Heads,head,slot),0);
        }
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,48*KiB);
        auto fp=ub.GetWithOffset<float>(64*Columns,0);auto bf=ub.GetWithOffset<bfloat16_t>(8192,32*KiB);
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(Heads)+group*RecordBytes+State));
        if(cfg->hasInitial){
            AscendC::GlobalTensor<float> ig;ig.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initial+head*64*KiB));
            AscendC::DataCopyParams cp{64,uint16_t(Columns/8),uint16_t((128-Columns)/8),0};AscendC::DataCopy(fp,ig[lane*8192+band*Columns],cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(bf,fp,AscendC::RoundMode::CAST_RINT,64*Columns);
        }else AscendC::Duplicate(bf,static_cast<bfloat16_t>(0),64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(state[lane*64*Columns],bf,64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        if(lane==0)AscendC::WriteGmBypassDCache<int32_t>(HReady(workspace,Heads,group),0);
        // The packed-Gamma consumer needs one constant zero NZ matrix.
        if(group==0){
            AscendC::Duplicate(bf,static_cast<bfloat16_t>(0),8192);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::GlobalTensor<bfloat16_t> zero;zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(Heads)));
            AscendC::DataCopy(zero[lane*8192],bf,8192);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
#endif
}
template<uint32_t Heads>
__aicore__ inline void ConsumeDynamic(GM_ADDR v,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu){
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t group=Repair::Group()-Producers,chunks=uint32_t(cfg->chunks),total=chunks*Heads*Bands;
    const uint32_t jobs=(total+Consumers-1-group)/Consumers,sequences=cfg->reserved?uint32_t(cfg->reserved):1;
    const auto* boundaries=reinterpret_cast<const __gm__ int64_t*>(cu);
    AscendC::TPipe pipe;
#if defined(__DAV_C220_CUBE__)
    PairCube cube;cube.Init(pipe,workspace,Heads);auto published=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    // C < logical-head count guarantees that preprojecting n+2 cannot wait
    // for this group's unfinished n. The predecessor is an earlier global job.
    if constexpr(!KDA_NATIVE_DYNAMIC_OPPORTUNISTIC)for(uint32_t n=0;n<jobs && n<2;++n){
        const uint32_t job=group+Consumers*n,logical=job%(Heads*Bands),head=logical/Bands,band=logical%Bands,chunk=job/(Heads*Bands);
        PcWaitEpoch(HReady(workspace,Heads,logical),chunk);
        bool reset=false;for(uint32_t seq=1;seq<sequences;++seq)reset|=chunk==uint32_t(boundaries[seq]/32);
        if(reset)AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(4);
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(Heads)+logical*RecordBytes+State));
        LoadProjectState128<Columns>(cube.nz[HOffset(n&1U,chunk&1U)],state);
        cube.Project<Heads>(workspace,head,n&1U,band,chunk,n);
    }
    uint32_t projected=0;
    for(uint32_t n=0;n<jobs;++n){
        if constexpr(KDA_NATIVE_DYNAMIC_OPPORTUNISTIC){
            if(projected==n){ProjectJob<Heads>(cube,workspace,group,n,sequences,boundaries);++projected;}
            // Keep two E accumulators only when the next chain and producer
            // record are already available. Otherwise finish the ready job.
            if(projected<jobs && projected==n+1 && CanProject<Heads>(workspace,group,projected,sequences,boundaries)){
                ProjectJob<Heads>(cube,workspace,group,projected,sequences,boundaries);++projected;
            }
        }
        const uint32_t job=group+Consumers*n,logical=job%(Heads*Bands),head=logical/Bands,band=logical%Bands,chunk=job/(Heads*Bands);
        bool sequenceEnd=chunk+1==chunks;
        for(uint32_t seq=1;seq<sequences;++seq)sequenceEnd|=chunk+1==uint32_t(boundaries[seq]/32);
        cube.Finish<Heads,Consumers,true>(workspace,output,head,n&1U,band,chunk,cfg->exportState && sequenceEnd,n);
        // FIX_M/FIX_MTE2 are not a scalar publication fence. Retire GM state
        // before advertising it to a different group's polling scalar core.
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(published));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(published));
        if(cfg->exportState && sequenceEnd)AscendC::CrossCoreWaitFlag<0x2,PIPE_S>(6);
        AscendC::WriteGmBypassDCache<int32_t>(HReady(workspace,Heads,logical),int32_t(chunk+1));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        if(!KDA_NATIVE_DYNAMIC_OPPORTUNISTIC && n+2<jobs){
            const uint32_t next=group+Consumers*(n+2),nl=next%(Heads*Bands),nh=nl/Bands,nb=nl%Bands,nc=next/(Heads*Bands);
            PcWaitEpoch(HReady(workspace,Heads,nl),nc);
            bool reset=false;for(uint32_t seq=1;seq<sequences;++seq)reset|=nc==uint32_t(boundaries[seq]/32);
            if(reset)AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(4);
            AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(Heads)+nl*RecordBytes+State));
            LoadProjectState128<Columns>(cube.nz[HOffset(n&1U,nc&1U)],state);
            cube.Project<Heads>(workspace,nh,n&1U,nb,nc,n+2);
        }
    }
    cube.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(published);
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,80*KiB);
    auto hh=ub.GetWithOffset<float>(64*Columns,0),d=ub.GetWithOffset<float>(16*Columns,32*KiB),work=ub.GetWithOffset<float>(16*Columns,40*KiB);
    auto values=ub.GetWithOffset<bfloat16_t>(16*Columns,48*KiB),roundedCorr=ub.GetWithOffset<bfloat16_t>(16*Columns,52*KiB),dinput=ub.GetWithOffset<bfloat16_t>(16*Columns,56*KiB),roundedState=ub.GetWithOffset<bfloat16_t>(64*Columns,64*KiB);
    auto beta=ub.GetWithOffset<float>(16,60*KiB),rows=ub.GetWithOffset<float>(128,61*KiB);
    AscendC::GlobalTensor<bfloat16_t> vg;vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    for(uint32_t n=0;n<jobs;++n){
        const uint32_t job=group+Consumers*n,logical=job%(Heads*Bands),head=logical/Bands,band=logical%Bands,chunk=job/(Heads*Bands),slot=chunk%4,epoch=chunk/4+1;
        uint32_t sequence=0;for(uint32_t seq=1;seq<sequences;++seq)if(chunk>=uint32_t(boundaries[seq]/32))sequence=seq;
        const bool reset=sequence>0 && chunk==uint32_t(boundaries[sequence]/32);
        const bool sequenceEnd=chunk+1==(sequence+1==sequences?chunks:uint32_t(boundaries[sequence+1]/32));
        GM_ADDR scratch=workspace+Scratch(Heads)+logical*RecordBytes;GM_ADDR flags=workspace+Flags(Heads);
        AscendC::GlobalTensor<bfloat16_t> state,corr,dbf;AscendC::GlobalTensor<float> meta,df;
        state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
        meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace+uint64_t(head)*HeadBytes+4*RecordBytes+slot*PcMetadataBytes));
        if(reset){
            PcWaitEpoch(HReady(workspace,Heads,logical),chunk);
            AscendC::Duplicate(roundedState,static_cast<bfloat16_t>(0),64*Columns);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::DataCopy(state[lane*64*Columns],roundedState,64*Columns);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(4);
        }
        PcWaitEpoch(PcFactorEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands),epoch);
        AscendC::DataCopy(beta,meta[lane*16],16);
        for(uint32_t row=0;row<16;++row)AscendC::DataCopy(values[row*Columns],vg[(uint64_t(chunk*32+lane*16+row)*Heads+head)*128+band*Columns],Columns);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapCubeFlag(n,0));
        if constexpr(KDA_D_BRIDGE_BF16){AscendC::DataCopy(dinput,dbf[lane*16*Columns],16*Columns);AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::Cast(d,dinput,AscendC::RoundMode::CAST_NONE,16*Columns);AscendC::PipeBarrier<PIPE_V>();}
        else AscendC::DataCopy(d,df[lane*16*Columns],16*Columns);
        if constexpr(Columns==128)CorrectValues16Batch128(values,d,beta,work,rows,roundedCorr);else CorrectValues16Batch64(values,d,beta,work,rows,roundedCorr);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::DataCopy(corr[lane*16*Columns],roundedCorr,16*Columns);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(MapVecFlag(n,0));
        if(cfg->exportState && sequenceEnd){
            AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(5);AscendC::DataCopy(roundedState,state[lane*64*Columns],64*Columns);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::Cast(hh,roundedState,AscendC::RoundMode::CAST_NONE,64*Columns);
            AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final+(uint64_t(sequence)*Heads+head)*64*KiB));
            AscendC::DataCopyParams cp{64,uint16_t(Columns/8),0,uint16_t((128-Columns)/8)};
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::DataCopy(fg[lane*8192+band*Columns],hh,cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(6);
        }
    }
#endif
    AscendC::PipeBarrier<PIPE_ALL>();
}
template<uint32_t Heads>
__aicore__ inline void RunDynamic(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu){
    InitializeDynamic<Heads>(initial,workspace,config);AscendC::SyncAll<false>();
    if(Repair::Group()<Producers)Produce<Heads,Producers,Consumers>(q,k,v,g,beta,alog,dt,workspace,uint32_t(reinterpret_cast<const __gm__ Config*>(config)->chunks));
    else ConsumeDynamic<Heads>(v,workspace,output,final,config,cu);
}
}
