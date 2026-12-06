// Private complete Prepare/Solve -> original Y -> Gamma-diagonal L1 state pipeline.
#pragma once
#include "h026.h"
#include "h022.h"
#include "h017.h"
#include "h004.h"
#ifndef FLC32V07_KDA_NATIVE_VALUE_BANDS
#define FLC32V07_KDA_NATIVE_VALUE_BANDS 1
#endif
#ifndef FLC32V07_KDA_NATIVE_TRACE
#define FLC32V07_KDA_NATIVE_TRACE false
#endif
#ifndef FLC32V07_KDA_NATIVE_PACKED_GAMMA
#define FLC32V07_KDA_NATIVE_PACKED_GAMMA false
#endif
#ifndef FLC32V07_KDA_NATIVE_V_BATCH
#define FLC32V07_KDA_NATIVE_V_BATCH false
#endif
#ifndef FLC32V07_KDA_NATIVE_MERGED_READY
#define FLC32V07_KDA_NATIVE_MERGED_READY false
#endif
#ifndef FLC32V07_KDA_NATIVE_PACK_V
#define FLC32V07_KDA_NATIVE_PACK_V false
#endif
#ifndef FLC32V07_KDA_NATIVE_SINGLE_FREE
#define FLC32V07_KDA_NATIVE_SINGLE_FREE false
#endif
namespace FLC32V07_KdaForward::FLC32V07_Arch22::FLC32V07_Chunk32::FLC32V07_NativeCuAvRoles {
constexpr uint32_t Tasks=24,ConsumerCount=16,ProducerCount=4,SupplyCount=32;
constexpr uint32_t Bands=FLC32V07_KDA_NATIVE_VALUE_BANDS,Columns=128/Bands;
static_assert(Bands==1 && FLC32V07_KDA_NATIVE_PACKED_GAMMA && FLC32V07_KDA_C32_Y_FULL_FIX);
constexpr uint32_t HeadBytes=PcHeadBytes;
__aicore__ inline uint64_t Scratch(uint32_t h){return uint64_t(Tasks)*HeadBytes;}
__aicore__ inline uint64_t Flags(uint32_t h){return Scratch(h)+uint64_t(ConsumerCount)*RecordBytes;}
__aicore__ inline uint64_t GammaFlags(uint32_t h){return Flags(h)+uint64_t(Tasks)*3648;}
__aicore__ inline uint64_t Identity(uint32_t h){return GammaFlags(h)+uint64_t(Tasks)*512;}
__aicore__ inline __gm__ int32_t* GammaEpoch(GM_ADDR w,uint32_t h,uint32_t head,uint32_t slot){return reinterpret_cast<__gm__ int32_t*>(w+GammaFlags(h)+(head*4+slot)*128);}
struct Config {uint64_t heads,chunks,dual,hasInitial,exportState,reserved;};
__aicore__ inline __gm__ int32_t* DReady(GM_ADDR w,uint32_t consumer){return reinterpret_cast<__gm__ int32_t*>(w+Identity(8)+32*KiB+consumer*128);}
__aicore__ inline __gm__ int32_t* CorrReady(GM_ADDR w,uint32_t consumer){return DReady(w,ConsumerCount+consumer);}

__aicore__ inline void Trace(GM_ADDR workspace,uint32_t heads,uint32_t field,uint64_t value){
    if constexpr(FLC32V07_KDA_NATIVE_TRACE)AscendC::WriteGmBypassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t*>(workspace+Identity(heads)+32*KiB+4096+FLC32V07_Repair::Group()*1024+field*128),value);
}
__aicore__ inline void VectorTrace(GM_ADDR workspace,uint32_t field,uint64_t value){
    if constexpr(FLC32V07_KDA_NATIVE_TRACE)AscendC::WriteGmBypassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t*>(workspace+Identity(8)+32*KiB+4096+(20+FLC32V07_Repair::Group()*2+AscendC::GetSubBlockIdx())*1024+field*128),value);
}
__aicore__ inline void Initialize(GM_ADDR workspace,uint32_t heads) {
#if defined(__DAV_C220_VEC__)
    const uint32_t group=FLC32V07_Repair::Group(),lane=AscendC::GetSubBlockIdx();
    if(group>=ProducerCount){
        const uint32_t stream=group-ProducerCount,head=stream%8;GM_ADDR flags=workspace+Flags(heads);
        for(uint32_t seq=(stream<8?2:0);seq<(stream<8?3:2);++seq){
            const uint32_t task=seq*8+head,index=2*task+lane;
            for(uint32_t slot=0;slot<4;++slot){
                if(lane==0)AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,heads,task,slot),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Tasks,slot,index),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*Tasks,slot,index),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Tasks,slot,index),0);
            }
        }
        const uint32_t ordinal=group-ProducerCount;
        AscendC::WriteGmBypassDCache<int32_t>(lane==0?DReady(workspace,ordinal):CorrReady(workspace,ordinal),0);
        // Both AVs initialize separate 64-row halves before the global start.
        AscendC::TPipe statePipe;AscendC::TBuf<AscendC::TPosition::VECCALC> stateUb;statePipe.InitBuffer(stateUb,16*KiB);
        auto zero=stateUb.Get<bfloat16_t>();AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(8)+ordinal*RecordBytes+State));
        AscendC::DataCopy(state[lane*8192],zero,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if(group==0) {
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto x=ub.Get<bfloat16_t>();AscendC::Duplicate(x,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        if constexpr(!FLC32V07_KDA_NATIVE_PACKED_GAMMA)for(uint32_t row=0;row<64;++row)x.SetValue(row*128+lane*64+row,static_cast<bfloat16_t>(1));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        AscendC::DataCopy(gm[lane*8192],x,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
}
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PrepareFactorsGlobal(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> alog,AscendC::GlobalTensor<float> dt,
    AscendC::GlobalTensor<bfloat16_t> p,AscendC::GlobalTensor<float> meta,
    GM_ADDR workspace,GM_ADDR flags,uint32_t heads,uint32_t head,uint32_t chunk,uint32_t bank,uint32_t task,uint32_t local){
    PrepareGatePrefix32(ub,g,beta,alog,dt,chunk*32,head,heads,bank,-5.0F);
    if constexpr(FLC32V07_KDA_C32_SCORE_ORDER==0){
        PrepareFactors32<true,true,false>(ub,q,k,g,beta,alog,dt,p,chunk*32,head,heads,0,bank,0.08837890625F,-5.0F);
        PrepareFactors32<true,true,false>(ub,q,k,g,beta,alog,dt,p,chunk*32,head,heads,1,bank,0.08837890625F,-5.0F);
    }else{
        PrepareFactors32<true,true,false,1>(ub,q,k,g,beta,alog,dt,p,chunk*32,head,heads,0,bank,0.08837890625F,-5.0F);
        PrepareFactors32<true,true,false,2>(ub,q,k,g,beta,alog,dt,p,chunk*32,head,heads,1,bank,0.08837890625F,-5.0F);
        G4ProjectHalf<true>(ub,p,0,bank,0.08837890625F);G4ProjectHalf<false>(ub,p,1,bank,0.08837890625F);
    }
    auto betaLocal=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto gammaLocal=ub.GetWithOffset<float>(128,MetadataUb+bank*2*KiB+128);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(meta,betaLocal,32);AscendC::DataCopy(meta[32],gammaLocal,128);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*Tasks,local%4,2*task),int32_t(local/4+1));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    // Diagonal Gamma is generated online, never uploaded by the host.
    auto raw=ub.GetWithOffset<bfloat16_t>(16384,StateUb);
    auto gamma=ub.GetWithOffset<float>(136,MetadataUb+(bank)*2*KiB+128);
    auto rows=ub.GetWithOffset<float>(512,32*KiB);
    auto work=ub.GetWithOffset<float>(8192,WorkUb);
    if constexpr(FLC32V07_KDA_NATIVE_PACKED_GAMMA){
        auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);
        gamma.SetValue(128,0.0F); // reserved metadata padding, never beta/gamma input
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::Gather(work,gamma,indices,0,2048);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(raw,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(p[State/2],raw,2048);
    }else{
    AscendC::GlobalTensor<bfloat16_t> id;id.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
    AscendC::DataCopy(raw,id,16384);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    for(uint32_t half=0;half<2;++half){
        PrepareScaledState64<128>(raw[half*8192],gamma[half*64],work,rows);
        AscendC::Cast(raw[half*8192],work,AscendC::RoundMode::CAST_RINT,8192);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(p[State/2],raw,16384);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}

__aicore__ inline void ProduceVector(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks,uint32_t worker){
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes+8*KiB);
    auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);AscendC::Duplicate(indices,uint32_t(512),2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for(uint32_t b=0;b<8;++b)for(uint32_t r=0;r<16;++r)indices.SetValue(b*256+r*17,(b*16+r)*4);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    AscendC::GlobalTensor<bfloat16_t> qg,kg,vg,record;AscendC::GlobalTensor<float> gg,bg,ag,dg,meta,score;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
    GM_ADDR flags=workspace+Flags(8);
    uint64_t begin=0,at=0,freeWait=0,scoreWait=0,prepareElapsed=0,solveElapsed=0;
    if constexpr(FLC32V07_KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    for(uint32_t f=worker,n=0;f<8*chunks;f+=SupplyCount,++n){
        const auto j=FLC32V07_CuSplitSchedule::Decode(f,firstCut,shortChunks);const uint32_t head=j.head,chunk=j.chunk,task=j.task,local=j.local,slot=local%4,epoch=local/4+1,bank=n&1U;
        if constexpr(FLC32V07_KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if(local>=4)for(uint32_t lane=0;lane<2;++lane)PcWaitEpoch(PcFreeEpochPtr(flags,2*Tasks,slot,2*task+lane),epoch-1);
        if constexpr(FLC32V07_KDA_NATIVE_TRACE){freeWait+=AscendC::GetSystemCycle()-at;at=AscendC::GetSystemCycle();}
        GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+4*RecordBytes+slot*PcMetadataBytes));
        score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
        PrepareFactorsGlobal(ub,qg,kg,gg,bg,ag,dg,record,meta,workspace,flags,8,head,chunk,bank,task,local);
        AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,8,task,slot),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        if constexpr(FLC32V07_KDA_NATIVE_TRACE){prepareElapsed+=AscendC::GetSystemCycle()-at;at=AscendC::GetSystemCycle();}
        PcWaitEpoch(PcSolveEpochPtr(flags,2*Tasks,slot,2*task+1),epoch);
        if constexpr(FLC32V07_KDA_NATIVE_TRACE){scoreWait+=AscendC::GetSystemCycle()-at;at=AscendC::GetSystemCycle();}
            constexpr uint32_t x=WorkUb;
            auto betas=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
            auto scores=ub.GetWithOffset<float>(2048,x),inverse=ub.GetWithOffset<float>(1024,x+8*KiB),lower=ub.GetWithOffset<float>(1024,x+12*KiB);
            auto neg=ub.GetWithOffset<float>(32,x+16*KiB),row=ub.GetWithOffset<float>(32,x+16*KiB+128);
            auto index=ub.GetWithOffset<int32_t>(32,x+16*KiB+256),indices=ub.GetWithOffset<int32_t>(1024,x+20*KiB);
            auto gathered=ub.GetWithOffset<float>(1024,x+24*KiB),coeff=ub.GetWithOffset<float>(7936,x+28*KiB);
            auto mo=ub.GetWithOffset<bfloat16_t>(1024,x+60*KiB),ao=ub.GetWithOffset<bfloat16_t>(1024,x+62*KiB);
            AscendC::DataCopy(scores,score,2048);SolveScore32(scores,betas,inverse,lower,coeff,row,index,indices,gathered,neg,mo,ao);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(record[MA/2],mo,1024);AscendC::DataCopy(record[MA/2+1024],ao,1024);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);

        AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Tasks,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        if constexpr(FLC32V07_KDA_NATIVE_TRACE)solveElapsed+=AscendC::GetSystemCycle()-at;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(FLC32V07_KDA_NATIVE_TRACE){VectorTrace(workspace,0,AscendC::GetSystemCycle()-begin);VectorTrace(workspace,1,freeWait);VectorTrace(workspace,2,scoreWait);VectorTrace(workspace,3,prepareElapsed);VectorTrace(workspace,4,solveElapsed);}
}
__aicore__ inline void CorrectOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,GM_ADDR v,GM_ADDR workspace,
    uint32_t head,uint32_t consumer,uint32_t chunk,uint32_t task,uint32_t local){
    auto d=ub.GetWithOffset<float>(2048,32*KiB),work=ub.GetWithOffset<float>(2048,40*KiB);
    auto values=ub.GetWithOffset<bfloat16_t>(2048,48*KiB),rounded=ub.GetWithOffset<bfloat16_t>(2048,52*KiB),dinput=ub.GetWithOffset<bfloat16_t>(2048,56*KiB);
    auto beta=ub.GetWithOffset<float>(16,60*KiB),rows=ub.GetWithOffset<float>(128,61*KiB);
    GM_ADDR scratch=workspace+Scratch(8)+consumer*RecordBytes;
    AscendC::GlobalTensor<bfloat16_t> vg,corr,dbf;AscendC::GlobalTensor<float> df,meta;
    vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));
    dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
    meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace+uint64_t(task)*HeadBytes+4*RecordBytes+(local%4)*PcMetadataBytes));
    for(uint32_t half=0;half<2;++half){
        AscendC::DataCopy(beta,meta[half*16],16);
        AscendC::DataCopyParams cp{16,8,56,0};AscendC::DataCopy(values,vg[(uint64_t(chunk*32+half*16)*8+head)*128],cp);
        if constexpr(FLC32V07_KDA_D_BRIDGE_BF16){
            AscendC::DataCopy(dinput,dbf[half*2048],2048);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(d,dinput,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        }else AscendC::DataCopy(d,df[half*2048],2048);
        CorrectValues16Batch128(values,d,beta,work,rows,rounded);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(corr[half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}
__aicore__ inline void CorrectVector(GM_ADDR v,GM_ADDR workspace,uint32_t head,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks){
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,80*KiB);
    uint64_t begin=0,at=0,busy=0;if constexpr(FLC32V07_KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    uint32_t next[2]={0,0},length[2]={chunks-shortChunks,shortChunks},turn=0;
    while(next[0]<length[0] || next[1]<length[1]){
        bool worked=false;
        for(uint32_t attempt=0;attempt<2;++attempt){
            const uint32_t side=(turn+attempt)&1U,step=next[side],consumer=head+side*8;
            if(step>=length[side] || AscendC::ReadGmBypassDCache<int32_t>(DReady(workspace,consumer))<int32_t(step+1))continue;
            const uint32_t chunk=side?step:shortChunks+step,seq=side?(chunk>=firstCut?1U:0U):2U,task=seq*8+head,local=chunk-(seq==2?shortChunks:(seq==1?firstCut:0));
            if constexpr(FLC32V07_KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
            CorrectOne(ub,v,workspace,head,consumer,chunk,task,local);
            AscendC::WriteGmBypassDCache<int32_t>(CorrReady(workspace,consumer),int32_t(step+1));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
            if constexpr(FLC32V07_KDA_NATIVE_TRACE)busy+=AscendC::GetSystemCycle()-at;
            ++next[side];turn=side^1U;worked=true;break;
        }
        if(!worked){const uint64_t retry=AscendC::GetSystemCycle()+4;while(AscendC::GetSystemCycle()<retry){}}
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(FLC32V07_KDA_NATIVE_TRACE){VectorTrace(workspace,0,AscendC::GetSystemCycle()-begin);VectorTrace(workspace,1,busy);}
}
__aicore__ inline void ExportVector(GM_ADDR workspace,GM_ADDR final,uint32_t head){
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,80*KiB);
    auto fp=ub.Get<float>();auto bf=ub.GetWithOffset<bfloat16_t>(8192,64*KiB);
    AscendC::GlobalTensor<bfloat16_t> state;AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final));
    for(uint32_t seq=0;seq<3;++seq){
        const uint32_t consumer=head+(seq==2?0:8);
        state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(8)+consumer*RecordBytes+seq*32*KiB));
        for(uint32_t half=0;half<2;++half){
            AscendC::DataCopy(bf,state[half*8192],8192);AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(fp,bf,AscendC::RoundMode::CAST_NONE,8192);AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(fg[(seq*8+head)*16384+half*8192],fp,8192);AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
#if defined(__DAV_C220_CUBE__)
__aicore__ inline void ProduceScoreCube(GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks){
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    auto publish=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();GM_ADDR flags=workspace+Flags(8);
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    uint64_t begin=0,at=0,factorWait=0;if constexpr(FLC32V07_KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    for(uint32_t f=FLC32V07_Repair::Group(),n=0;f<8*chunks;f+=ProducerCount,++n){
        const auto j=FLC32V07_CuSplitSchedule::Decode(f,firstCut,shortChunks);const uint32_t slot=j.local%4,epoch=j.local/4+1,pb=(n&1U)*PFieldBytes/2;
        GM_ADDR rec=workspace+uint64_t(j.task)*HeadBytes+slot*RecordBytes;record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
        if constexpr(FLC32V07_KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcFactorEpochPtr(flags,2*Tasks,slot,2*j.task),epoch);
        if constexpr(FLC32V07_KDA_NATIVE_TRACE)factorWait+=AscendC::GetSystemCycle()-at;
        LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
        ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
        AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Tasks,slot,2*j.task+1),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(FLC32V07_KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));Trace(workspace,8,0,AscendC::GetSystemCycle()-begin);Trace(workspace,8,1,factorWait);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(publish);
}
__aicore__ inline void ConsumeCube(GM_ADDR v,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu)
{
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t heads=8,ordinal=FLC32V07_Repair::Group()-ProducerCount,head=ordinal%8,band=0,chunks=uint32_t(cfg->chunks);
    const uint32_t sequences=cfg->reserved?uint32_t(cfg->reserved):1;
    const auto* boundaries=reinterpret_cast<const __gm__ uint64_t*>(cu);
    const uint32_t firstCut=uint32_t(boundaries[1]/32),shortChunks=uint32_t(boundaries[2]/32);
    const uint32_t firstChunk=ordinal<8?shortChunks:0,pastChunk=ordinal<8?chunks:shortChunks;
    uint32_t sequence=ordinal<8?2:0,endChunk=ordinal<8?chunks:firstCut;
    GM_ADDR scratch=workspace+Scratch(heads)+ordinal*RecordBytes;
    GM_ADDR flags=workspace+Flags(heads);
    AscendC::TPipe pipe;
    uint64_t begin=0,at=0,wf=0,wg=0,ws=0,wc=0;if constexpr(FLC32V07_KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    AscendC::GlobalTensor<bfloat16_t> state,corr,dbf,record,out;
    AscendC::GlobalTensor<float> df;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Ccorr));
    dbf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+Score));
    df.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch+D));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,144*KiB);pipe.InitBuffer(l0a,64*KiB);pipe.InitBuffer(l0b,56*KiB);pipe.InitBuffer(l0c,128*KiB);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents e;e.Init(pipe);
    auto localRead=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE1>();
    auto localWrite=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE2>();
    auto readsRetired=pipe.AllocEventID<AscendC::HardEvent::MTE2_S>();
    auto dRetired=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    LoadProjectState128<Columns>(nz[80*KiB/2],state);
    if constexpr(FLC32V07_KDA_NATIVE_PACKED_GAMMA){
        AscendC::GlobalTensor<bfloat16_t> zero;zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        LoadProjectState128(nz[48*KiB/2],zero);
    }
    for(uint32_t chunk=firstChunk;chunk<pastChunk;++chunk){
        const bool reset=chunk>firstChunk && chunk==endChunk;
        if(reset){++sequence;endChunk=uint32_t(boundaries[sequence+1]/32);}
        const bool sequenceEnd=chunk+1==endChunk;
        const uint32_t step=chunk-firstChunk,task=sequence*8+head;
        const uint32_t local=chunk-(sequence==2?shortChunks:(sequence==1?firstCut:0));
        const uint32_t slot=local%4,epoch=local/4+1;
        GM_ADDR rec=workspace+uint64_t(task)*HeadBytes+slot*RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        if constexpr(FLC32V07_KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(FLC32V07_KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        else PcWaitEpoch(PcFactorEpochPtr(flags,2*Tasks,slot,2*task),epoch);
        if constexpr(FLC32V07_KDA_NATIVE_TRACE)wf+=AscendC::GetSystemCycle()-at;
        const uint32_t oldH=(80+32*(step&1U))*KiB/2,newH=(112-32*(step&1U))*KiB/2;
        if(reset)LoadProjectState128<Columns>(nz[oldH],state);
        LoadProjectFactor32(nz,record[KplusP/2]);LoadProjectFactor32(nz[8*KiB/2],record[QplusP/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<32,128>(aa,nz);BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        AscendC::MmadParams mm{};mm.m=32;mm.n=Columns;mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto p=AscendC::FixpipeParamsV220(Columns,32,32,Columns,false);
        if constexpr(FLC32V07_KDA_D_BRIDGE_BF16){p.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(dbf,cc[32*KiB/4],p);}
        else {p.quantPre=QuantMode_t::NoQuant;AscendC::Fixpipe<float,float,ProjectNdOutput>(df,cc[32*KiB/4],p);}
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));
        AscendC::WriteGmBypassDCache<int32_t>(DReady(workspace,ordinal),int32_t(step+1));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        AscendC::Mmad(cc,aa[8*KiB/2],bb,mm);
        if constexpr(FLC32V07_KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(!FLC32V07_KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        if constexpr(FLC32V07_KDA_NATIVE_TRACE)wg+=AscendC::GetSystemCycle()-at;
        if constexpr(FLC32V07_KDA_NATIVE_PACKED_GAMMA){
            // Eight 16x16 diagonal NZ fractals; off-diagonal L1 initialized once.
            AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],record[State/2],diag);
        }else LoadProjectState128(nz[48*KiB/2],record[State/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;AscendC::Mmad(cc[64*KiB/4],aa[32*KiB/2],bb,mm);
        if constexpr(FLC32V07_KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcSolveEpochPtr(flags,2*Tasks,slot,2*task),epoch);
        if constexpr(FLC32V07_KDA_NATIVE_TRACE)ws+=AscendC::GetSystemCycle()-at;
        if constexpr(FLC32V07_KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(CorrReady(workspace,ordinal),step+1);
        if constexpr(FLC32V07_KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));wc+=AscendC::GetSystemCycle()-at;}
        LoadProjectFactor32(nz[16*KiB/2],record[KresP/2]);LoadProjectFactor32<Columns>(nz[32*KiB/2],corr);
        AscendC::Nd2NzParams ma{};ma.ndNum=1;ma.nValue=32;ma.dValue=32;ma.srcDValue=32;ma.dstNzNStride=1;ma.dstNzC0Stride=32;
        AscendC::DataCopy(nz[24*KiB/2],record[MA/2],ma);AscendC::DataCopy(nz[26*KiB/2],record[MA/2+1024],ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkDeltaLeft(aa[16*KiB/2],nz[16*KiB/2]);BulkLeft<32,32>(aa[24*KiB/2],nz[24*KiB/2]);
        BulkLeft<32,32>(aa[26*KiB/2],nz[26*KiB/2]);BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        // Corr-ready proves both AIV metadata readers retired. All AIC record
        // reads precede this MTE2_S; the remaining recurrence uses only L0/L1.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
        // This AIC is the sole final reader/releaser of the complete record.
        // Corr-ready already joins both AIV readers; a mirrored Free is optional.
        for(uint32_t lane=0;lane<2;lane+=(FLC32V07_KDA_NATIVE_SINGLE_FREE?2:1))AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*Tasks,slot,2*task+lane),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        // D FIX must retire before its C storage is reused by Y.
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        mm.m=32;mm.k=32;mm.cmatrixInitVal=true;AscendC::Mmad(cc[32*KiB/4],aa[24*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
        if constexpr(FLC32V07_KDA_C32_Y_FULL_FIX){
            auto y=AscendC::FixpipeParamsV220(Columns,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2],cc[32*KiB/4],y);
        }else for(uint32_t col=0;col<Columns/16;++col){auto y=AscendC::FixpipeParamsV220(16,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2+col*512],cc[32*KiB/4+col*512],y);}
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        BulkRight<32,Columns>(bb[40*KiB/2],nz[40*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;mm.cmatrixInitVal=false;AscendC::Mmad(cc[64*KiB/4],aa[16*KiB/2],bb[40*KiB/2],mm);
        mm.m=32;AscendC::Mmad(cc,aa[26*KiB/2],bb[40*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto h=AscendC::FixpipeParamsV220(Columns,128,128,128,false);h.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,AscendC::CFG_NZ>(nz[newH],cc[64*KiB/4],h);
        if(cfg->exportState && sequenceEnd){
            AscendC::GlobalTensor<bfloat16_t> aux;aux.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+sequence*32*KiB));
            auto hg=h;hg.dstStride=Columns;AscendC::Fixpipe<bfloat16_t,float,DeltaNdOutput>(aux,cc[64*KiB/4],hg);
        }
        auto o=AscendC::FixpipeParamsV220(Columns,32,32,heads*128,false);o.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(out[(uint64_t(chunk)*32*heads+head)*128+band*Columns],cc,o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(FLC32V07_KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));Trace(workspace,heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,heads,1,wf);Trace(workspace,heads,2,wg);Trace(workspace,heads,3,ws);Trace(workspace,heads,4,wc);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(dRetired);e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(localRead);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(localWrite);pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);
}
#endif
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,
    GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu){
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const auto* bounds=reinterpret_cast<const __gm__ uint64_t*>(cu);
    const uint32_t chunks=uint32_t(cfg->chunks),firstCut=uint32_t(bounds[1]/32),shortChunks=uint32_t(bounds[2]/32);
    if(bounds[0]!=0 || bounds[3]!=uint64_t(chunks)*32 || bounds[1]%32 || bounds[2]%32 || !FLC32V07_CuSplitSchedule::Supported(firstCut,shortChunks,chunks))return;
    if constexpr(FLC32V07_KDA_NATIVE_TRACE)for(uint32_t field=0;field<8;++field){
#if defined(__DAV_C220_CUBE__)
        Trace(workspace,8,field,0);
#elif defined(__DAV_C220_VEC__)
        VectorTrace(workspace,field,0);
#endif
    }
    Initialize(workspace,8);AscendC::SyncAll<false>();
    const uint32_t group=FLC32V07_Repair::Group();
#if defined(__DAV_C220_CUBE__)
    if(group<ProducerCount)ProduceScoreCube(workspace,chunks,firstCut,shortChunks);else ConsumeCube(v,initial,workspace,output,final,config,cu);
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();const int32_t worker=FLC32V07_CuSplitSchedule::SupplyWorker(group,lane),corrHead=FLC32V07_CuSplitSchedule::CorrHead(group,lane);
    if(worker>=0)ProduceVector(q,k,v,g,beta,alog,dt,workspace,chunks,firstCut,shortChunks,uint32_t(worker));
    else CorrectVector(v,workspace,uint32_t(corrHead),chunks,firstCut,shortChunks);
#endif
    if(cfg->exportState){
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        const int32_t corrHead=FLC32V07_CuSplitSchedule::CorrHead(group,AscendC::GetSubBlockIdx());if(corrHead>=0)ExportVector(workspace,final,uint32_t(corrHead));
#endif
    }
}
}
