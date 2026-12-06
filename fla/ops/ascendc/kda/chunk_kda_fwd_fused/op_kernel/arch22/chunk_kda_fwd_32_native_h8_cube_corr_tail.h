// Generated tail sibling; original aligned header is immutable.
// Private H8 dense: forty independent S0 workers, four score AIC, sixteen V64 state AIC.
// Eight shared factor slots per head; both band readers join before record reuse.
#pragma once
#include "chunk_kda_fwd_32_tail_memory.h"
#include "chunk_kda_fwd_32_tail_prepare.h"
#include "chunk_kda_fwd_32_wu_pool.h"
#include "chunk_kda_fwd_32_state_map.h"
#include "chunk_kda_fwd_32_repair_contract.h"
#include "chunk_kda_fwd_32_native_owner_head.h"
#include "chunk_kda_fwd_32_native_slots8_layout.h"
#include "chunk_kda_fwd_32_native_h8_cube_schedule.h"
#ifndef KDA_NATIVE_VALUE_BANDS
#define KDA_NATIVE_VALUE_BANDS 1
#endif
#ifndef KDA_NATIVE_TRACE
#define KDA_NATIVE_TRACE false
#endif
#ifndef KDA_NATIVE_PACKED_GAMMA
#define KDA_NATIVE_PACKED_GAMMA false
#endif
#ifndef KDA_NATIVE_V_BATCH
#define KDA_NATIVE_V_BATCH false
#endif
#ifndef KDA_NATIVE_MERGED_READY
#define KDA_NATIVE_MERGED_READY false
#endif
#ifndef KDA_NATIVE_PACK_V
#define KDA_NATIVE_PACK_V false
#endif
#ifndef KDA_NATIVE_SINGLE_FREE
#define KDA_NATIVE_SINGLE_FREE false
#endif
namespace KdaForward::Arch22::Chunk32::NativeH8CubeCorrTail {
using TailLayout=KdaC32Tail::Layout<8,1,14969856>;
using TailMemory=NativeTail::Memory<TailLayout>;
constexpr uint32_t PcSlots=NativeSlots8Layout::Slots;
__aicore__ inline __gm__ int32_t* PcFreeEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Free(aiv,slot,index));}
__aicore__ inline __gm__ int32_t* PcFactorEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Factor(aiv,slot,index));}
__aicore__ inline __gm__ int32_t* PcSolveEpochPtr(GM_ADDR base,uint32_t aiv,uint32_t slot,uint32_t index){return reinterpret_cast<__gm__ int32_t*>(base+NativeSlots8Layout::Solve(aiv,slot,index));}

constexpr uint32_t Bands=KDA_NATIVE_VALUE_BANDS,Columns=128/Bands;
static_assert(Bands==2 && KDA_NATIVE_PACKED_GAMMA && KDA_C32_Y_FULL_FIX && !KDA_NATIVE_TRACE);
constexpr uint32_t Heads=NativeH8CubeSchedule::Heads,Tasks=Heads,ConsumerCount=Heads*Bands,ProducerCount=20-ConsumerCount,SupplyCount=40;
static_assert(ConsumerCount==16 && ProducerCount==4 && Columns==64 && PcSlots==8);
static_assert(RecordBytes==NativeH8CubeSchedule::RecordBytes && PcMetadataBytes==NativeH8CubeSchedule::MetadataBytes);
constexpr uint32_t HeadBytes=PcSlots*(RecordBytes+PcMetadataBytes);
__aicore__ inline uint64_t Scratch(uint32_t h){return uint64_t(h)*HeadBytes;}
__aicore__ inline uint64_t Flags(uint32_t h){return Scratch(h)+uint64_t(h)*Bands*RecordBytes;}
__aicore__ inline uint64_t GammaFlags(uint32_t h){return Flags(h)+uint64_t(h)*Bands*NativeSlots8Layout::FlagsPerHeadBand;}
__aicore__ inline uint64_t Identity(uint32_t h){return GammaFlags(h)+uint64_t(h)*PcSlots*128;}
static_assert(NativeH8CubeSchedule::WorkspaceBytes==14969856);
__aicore__ inline __gm__ int32_t* GammaEpoch(GM_ADDR w,uint32_t h,uint32_t head,uint32_t slot){return reinterpret_cast<__gm__ int32_t*>(w+GammaFlags(h)+(head*PcSlots+slot)*128);}
struct Config {uint64_t heads,chunks,dual,hasInitial,exportState,reserved;};
__aicore__ inline void Trace(GM_ADDR workspace,uint32_t heads,uint32_t field,uint64_t value){
    if constexpr(KDA_NATIVE_TRACE)AscendC::WriteGmBypassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t*>(workspace+Identity(heads)+32*KiB+Repair::Group()*1024+field*128),value);
}
__aicore__ inline void Initialize(GM_ADDR workspace,uint32_t heads){
#if defined(__DAV_C220_VEC__)
    const uint32_t group=Repair::Group(),lane=AscendC::GetSubBlockIdx();
    if(group>=ProducerCount){
        const uint32_t consumer=group-ProducerCount,head=NativeH8CubeSchedule::Head(consumer,Bands),band=NativeH8CubeSchedule::Band(consumer,Bands);
        GM_ADDR flags=workspace+Flags(heads);
        for(uint32_t slot=0;slot<PcSlots;++slot){
            AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*ConsumerCount,slot,2*consumer+lane),0);
            if(band==0){
                AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*head+lane),0);
                AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*head+lane),0);
                if(lane==0)AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,heads,head,slot),0);
            }
        }
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto zero=ub.Get<bfloat16_t>();AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(heads)+consumer*RecordBytes+State));
        AscendC::DataCopy(state[lane*64*Columns],zero,64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    if(group==0){
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*KiB);
        auto zero=ub.Get<bfloat16_t>();AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        AscendC::DataCopy(gm[lane*8192],zero,8192);AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        if(lane==0){
            AscendC::Duplicate(zero,static_cast<bfloat16_t>(0),1024);AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            for(uint32_t i=0;i<32;++i)zero.SetValue(i*33,static_cast<bfloat16_t>(1));
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::DataCopy(gm[32*KiB/2],zero,1024);AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
#endif
}
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PrepareFactorsGlobal(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> alog,AscendC::GlobalTensor<float> dt,
    AscendC::GlobalTensor<bfloat16_t> p,AscendC::GlobalTensor<float> meta,
    GM_ADDR workspace,GM_ADDR flags,uint32_t heads,uint32_t head,uint32_t token,uint32_t bank,uint32_t task,uint32_t local){
    NativeTail::PrepareGatePrefix32Unaligned(ub,g,beta,alog,dt,token,head,heads,bank,-5.0F);
    if constexpr(KDA_C32_SCORE_ORDER==0){
        PrepareFactors32<true,true,false>(ub,q,k,g,beta,alog,dt,p,token,head,heads,0,bank,0.08837890625F,-5.0F);
        PrepareFactors32<true,true,false>(ub,q,k,g,beta,alog,dt,p,token,head,heads,1,bank,0.08837890625F,-5.0F);
    }else{
        PrepareFactors32<true,true,false,1>(ub,q,k,g,beta,alog,dt,p,token,head,heads,0,bank,0.08837890625F,-5.0F);
        PrepareFactors32<true,true,false,2>(ub,q,k,g,beta,alog,dt,p,token,head,heads,1,bank,0.08837890625F,-5.0F);
        G4ProjectHalf<true>(ub,p,0,bank,0.08837890625F);G4ProjectHalf<false>(ub,p,1,bank,0.08837890625F);
    }
    auto betaLocal=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    auto gammaLocal=ub.GetWithOffset<float>(128,MetadataUb+bank*2*KiB+128);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(meta,betaLocal,32);AscendC::DataCopy(meta[32],gammaLocal,128);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,local%PcSlots,2*task+1),int32_t(local/PcSlots+1));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    // Diagonal Gamma is generated online, never uploaded by the host.
    auto raw=ub.GetWithOffset<bfloat16_t>(16384,StateUb);
    auto gamma=ub.GetWithOffset<float>(136,MetadataUb+(bank)*2*KiB+128);
    auto rows=ub.GetWithOffset<float>(512,32*KiB);
    auto work=ub.GetWithOffset<float>(8192,WorkUb);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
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

__aicore__ inline void ScaleCubeCorr(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> vg,AscendC::GlobalTensor<bfloat16_t> record,uint32_t token,uint32_t head,uint32_t bank){
    auto rawK=ub.GetWithOffset<bfloat16_t>(2048,WorkUb),rawV=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+4*KiB);
    auto work=ub.GetWithOffset<float>(2048,WorkUb+8*KiB),rows=ub.GetWithOffset<float>(128,WorkUb+16*KiB);
    auto rounded=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+20*KiB);
    for(uint32_t half=0;half<2;++half){
        auto beta=ub.GetWithOffset<float>(16,MetadataUb+bank*2*KiB+half*64);
        AscendC::DataCopy(rawK,record[KplusP/2+half*2048],2048);
        AscendC::DataCopyParams cp{16,8,uint16_t((Heads-1)*8),0};AscendC::DataCopy(rawV,vg[(uint64_t(token+half*16)*Heads+head)*128],cp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Brcb(rows,beta,2,{1,8});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(work,rawK,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(work,work,-1.0F,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[KplusP/2+half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::Cast(work,rawV,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(work,work,rows,64,16,{1,1,0,16,16,1});AscendC::Mul(work[64],work[64],rows,64,16,{1,1,0,16,16,1});AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rounded,work,AscendC::RoundMode::CAST_RINT,2048);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(record[Ccorr/2+half*2048],rounded,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}
__aicore__ inline void PrepareOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> qg,AscendC::GlobalTensor<bfloat16_t> kg,AscendC::GlobalTensor<bfloat16_t> vg,
    AscendC::GlobalTensor<float> gg,AscendC::GlobalTensor<float> bg,
    AscendC::GlobalTensor<float> ag,AscendC::GlobalTensor<float> dg,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank,GM_ADDR config){
    const auto j=NativeH8CubeSchedule::Decode(f);
    const uint32_t head=j.head,chunk=j.chunk,task=j.task,local=j.local,slot=local%PcSlots,epoch=local/PcSlots+1;

    const uint32_t seq=task/8,token=TailMemory::Token(config,seq,local);
    TailMemory::Input(qg,workspace,config,seq,local,TailLayout::Q);TailMemory::Input(kg,workspace,config,seq,local,TailLayout::K);
    TailMemory::Input(vg,workspace,config,seq,local,TailLayout::V);TailMemory::Input(gg,workspace,config,seq,local,TailLayout::G);
    TailMemory::Input(bg,workspace,config,seq,local,TailLayout::Beta);
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> meta,score;
    GM_ADDR flags=workspace+Flags(Heads);
    GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+PcSlots*RecordBytes+slot*PcMetadataBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PrepareFactorsGlobal(ub,qg,kg,gg,bg,ag,dg,record,meta,workspace,flags,Heads,head,token,bank,task,local);
    ScaleCubeCorr(ub,vg,record,token,head,bank);
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,Heads,task,slot),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void SolveOne(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    GM_ADDR workspace,uint32_t firstCut,uint32_t shortChunks,uint32_t f,uint32_t bank){
    const auto j=NativeH8CubeSchedule::Decode(f);
    const uint32_t task=j.task,local=j.local,slot=local%PcSlots,epoch=local/PcSlots+1;
    GM_ADDR flags=workspace+Flags(Heads);GM_ADDR base=workspace+uint64_t(task)*HeadBytes;
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));
    score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
    PcWaitEpoch(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task+1),epoch);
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

    AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
__aicore__ inline void ProduceVector(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,uint32_t chunks,uint32_t firstCut,uint32_t shortChunks,uint32_t worker,GM_ADDR config){
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes+8*KiB+(KDA_NATIVE_GATE_PREINDEX?128:0));
    auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);AscendC::Duplicate(indices,uint32_t(512),2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for(uint32_t b=0;b<8;++b)for(uint32_t r=0;r<16;++r)indices.SetValue(b*256+r*17,(b*16+r)*4);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    if constexpr(KDA_NATIVE_GATE_PREINDEX){
        auto bi=ub.GetWithOffset<uint32_t>(32,UbBytes+8*KiB);const uint32_t head=NativeH8CubeSchedule::Decode(worker).head;
        for(uint32_t row=0;row<32;++row)bi.SetValue(row,(row*Heads+head)*sizeof(float));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    }
    AscendC::GlobalTensor<bfloat16_t> qg,kg,vg,record;AscendC::GlobalTensor<float> gg,bg,ag,dg,meta,score;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
    GM_ADDR flags=workspace+Flags(Heads);
    // Each worker owns one head and advances five chunks. No future-slot
    // lookahead: +5 is smaller than the eight-slot credit depth.
    for(uint32_t f=worker,n=0;f<Heads*chunks;f+=SupplyCount,++n){
        const auto j=NativeH8CubeSchedule::Decode(f);const uint32_t bank=n&1U;
        if(j.local>=PcSlots)for(uint32_t b=0;b<Bands;++b)PcWaitEpoch(PcFreeEpochPtr(flags,2*ConsumerCount,j.local%PcSlots,2*(j.head*Bands+b)),j.local/PcSlots);
        PrepareOne(ub,qg,kg,vg,gg,bg,ag,dg,workspace,firstCut,shortChunks,f,bank,config);
        SolveOne(ub,workspace,firstCut,shortChunks,f,bank);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}__aicore__ inline void ExportVector(GM_ADDR workspace,GM_ADDR final,uint32_t head){
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,80*KiB);
    auto fp=ub.Get<float>();auto bf=ub.GetWithOffset<bfloat16_t>(64*Columns,64*KiB);
    AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final));
    for(uint32_t band=0;band<Bands;++band){
        AscendC::GlobalTensor<bfloat16_t> state;state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Scratch(Heads)+(head*Bands+band)*RecordBytes));
        for(uint32_t half=0;half<2;++half){
            AscendC::DataCopy(bf,state[half*64*Columns],64*Columns);AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(fp,bf,AscendC::RoundMode::CAST_NONE,64*Columns);AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyParams cp{64,uint16_t(Columns/8),0,uint16_t((128-Columns)/8)};AscendC::DataCopy(fg[head*16384+half*8192+band*Columns],fp,cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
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
    auto publish=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();GM_ADDR flags=workspace+Flags(Heads);
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    uint64_t begin=0,at=0,factorWait=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
    for(uint32_t f=Repair::Group(),n=0;f<Heads*chunks;f+=ProducerCount,++n){
        const auto j=NativeH8CubeSchedule::Decode(f);const uint32_t slot=j.local%PcSlots,epoch=j.local/PcSlots+1,pb=(n&1U)*PFieldBytes/2;
        GM_ADDR rec=workspace+uint64_t(j.task)*HeadBytes+slot*RecordBytes;record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*j.task+1),epoch);
        if constexpr(KDA_NATIVE_TRACE)factorWait+=AscendC::GetSystemCycle()-at;
        LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
        ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
        AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*j.task+1),int32_t(epoch));AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));Trace(workspace,Heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,Heads,1,factorWait);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(publish);
}
__aicore__ inline void ConsumeCube(GM_ADDR v,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu)
{
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t heads=Heads,ordinal=Repair::Group()-ProducerCount,head=NativeH8CubeSchedule::Head(ordinal,Bands),band=NativeH8CubeSchedule::Band(ordinal,Bands),chunks=uint32_t(cfg->chunks);
    const uint32_t firstCut=0,shortChunks=0,firstChunk=0,pastChunk=chunks;
    uint32_t sequence=0,endChunk=chunks;
    GM_ADDR scratch=workspace+Scratch(heads)+ordinal*RecordBytes;
    GM_ADDR flags=workspace+Flags(heads);
    AscendC::TPipe pipe;
    uint64_t begin=0,at=0,wf=0,wg=0,ws=0,wc=0;if constexpr(KDA_NATIVE_TRACE)begin=AscendC::GetSystemCycle();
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
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        AscendC::GlobalTensor<bfloat16_t> zero;zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        LoadProjectState128(nz[48*KiB/2],zero);
    }
    AscendC::GlobalTensor<bfloat16_t> identity;identity.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(Heads)+32*KiB));
    LoadProjectFactor32<32>(nz[28*KiB/2],identity);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
    BulkLeft<32,32>(aa[28*KiB/2],nz[28*KiB/2]);
    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
    for(uint32_t chunk=firstChunk;chunk<pastChunk;++chunk){
        const bool reset=false;

        const bool sequenceEnd=chunk+1==endChunk;
        const uint32_t step=chunk,task=head;
        const uint32_t local=chunk;
        const uint32_t slot=local%PcSlots,epoch=local/PcSlots+1;
        const uint32_t outputToken=TailMemory::OutputToken(config,0,local);
        auto currentOut=out;TailMemory::Output(currentOut,workspace,config,0,local);
        GM_ADDR rec=workspace+uint64_t(task)*HeadBytes+slot*RecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(KDA_NATIVE_MERGED_READY)PcWaitEpoch(GammaEpoch(workspace,heads,task,slot),epoch);
        else PcWaitEpoch(PcFactorEpochPtr(flags,2*ConsumerCount,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)wf+=AscendC::GetSystemCycle()-at;
        const uint32_t oldH=(80+32*(step&1U))*KiB/2,newH=(112-32*(step&1U))*KiB/2;
        if(reset)LoadProjectState128<Columns>(nz[oldH],state);
        LoadProjectFactor32(nz,record[KplusP/2]);LoadProjectFactor32(nz[8*KiB/2],record[QplusP/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<32,128>(aa,nz);BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        AscendC::MmadParams mm{};mm.m=32;mm.n=Columns;mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        // Accumulate raw online BV into the negative beta-scaled projection.
        AscendC::Nd2NzParams bv{};bv.ndNum=1;bv.nValue=32;bv.dValue=Columns;bv.srcDValue=128;bv.dstNzNStride=1;bv.dstNzC0Stride=32;
        AscendC::DataCopy(nz[32*KiB/2],record[Ccorr/2+band*Columns],bv);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.k=32;mm.cmatrixInitVal=false;AscendC::Mmad(cc[32*KiB/4],aa[28*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        auto cp=AscendC::FixpipeParamsV220(Columns,32,32,32,false);cp.quantPre=QuantMode_t::F322BF16;
        AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[32*KiB/2],cc[32*KiB/4],cp);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        mm.k=128;mm.cmatrixInitVal=true;
        AscendC::Mmad(cc,aa[8*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        // FactorEven already dominates the actual Gamma DMA retirement.
        if constexpr(KDA_NATIVE_TRACE)wg+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_PACKED_GAMMA){
            // Eight 16x16 diagonal NZ fractals; off-diagonal L1 initialized once.
            AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],record[State/2],diag);
        }else LoadProjectState128(nz[48*KiB/2],record[State/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;AscendC::Mmad(cc[64*KiB/4],aa[32*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        PcWaitEpoch(PcSolveEpochPtr(flags,2*ConsumerCount,slot,2*task),epoch);
        if constexpr(KDA_NATIVE_TRACE)ws+=AscendC::GetSystemCycle()-at;
        LoadProjectFactor32(nz[16*KiB/2],record[KresP/2]);
        AscendC::Nd2NzParams ma{};ma.ndNum=1;ma.nValue=32;ma.dValue=32;ma.srcDValue=32;ma.dstNzNStride=1;ma.dstNzC0Stride=32;
        AscendC::DataCopy(nz[24*KiB/2],record[MA/2],ma);AscendC::DataCopy(nz[26*KiB/2],record[MA/2+1024],ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkDeltaLeft(aa[16*KiB/2],nz[16*KiB/2]);BulkLeft<32,32>(aa[24*KiB/2],nz[24*KiB/2]);
        BulkLeft<32,32>(aa[26*KiB/2],nz[26*KiB/2]);BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        // No Corr AIV readers exist in this complete path. All AIC record
        // reads precede this MTE2_S; the remaining recurrence uses only L0/L1.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
        // This AIC is the sole final reader/releaser of the complete record.
        // Every value band releases its own final-reader epoch.
        AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*ConsumerCount,slot,2*ordinal),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        // D FIX must retire before its C storage is reused by Y.
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        mm.m=32;mm.k=32;mm.cmatrixInitVal=true;AscendC::Mmad(cc[32*KiB/4],aa[24*KiB/2],bb[32*KiB/2],mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
        if constexpr(KDA_C32_Y_FULL_FIX){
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
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(currentOut[(uint64_t(outputToken)*heads+head)*128+band*Columns],cc,o);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(dRetired));Trace(workspace,heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,heads,1,wf);Trace(workspace,heads,2,wg);Trace(workspace,heads,3,ws);Trace(workspace,heads,4,wc);}
    pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(dRetired);e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(localRead);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(localWrite);pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);
}
#endif
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu){
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const uint32_t chunks=uint32_t(cfg->chunks),group=Repair::Group();
    Initialize(workspace,Heads);
#if defined(__DAV_C220_VEC__)
    TailMemory::Pack(q,k,v,g,beta,workspace,config,2*Repair::Group()+AscendC::GetSubBlockIdx());
#endif
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    if(group<ProducerCount)ProduceScoreCube(workspace,chunks,0,0);else ConsumeCube(v,initial,workspace,output,final,config,workspace+TailLayout::Meta);
#elif defined(__DAV_C220_VEC__)
    ProduceVector(q,k,v,g,beta,alog,dt,workspace,chunks,0,0,2*group+AscendC::GetSubBlockIdx(),config);
#endif
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
    TailMemory::Finish(workspace,output,config,2*Repair::Group()+AscendC::GetSubBlockIdx());
#endif
    if(cfg->exportState){
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        if(group>=ProducerCount && AscendC::GetSubBlockIdx()==1){const uint32_t consumer=group-ProducerCount;if(NativeH8CubeSchedule::Band(consumer,Bands)==0)ExportVector(workspace,final,NativeH8CubeSchedule::Head(consumer,Bands));}
#endif
    }
}
}
