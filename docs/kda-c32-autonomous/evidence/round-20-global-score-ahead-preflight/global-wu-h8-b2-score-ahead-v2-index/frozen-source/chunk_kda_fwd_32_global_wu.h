// Private full forward: forty independent AIV Prepare/Solve workers feed
// disjoint Cube producer/consumer roles through actual GM retirement epochs.
#pragma once
#include "chunk_kda_fwd_32_native_wu_resident.h"
#ifndef KDA_GLOBAL_WU_SCORE_AHEAD
#define KDA_GLOBAL_WU_SCORE_AHEAD false
#endif
namespace KdaForward::Arch22::Chunk32::GlobalWu {
using namespace NativeWuResident;
static_assert(KDA_NATIVE_WU_CUBE_Y && !KDA_NATIVE_TRACE && KDA_C32_SCORE_ORDER!=2);
#if defined(__DAV_C220_VEC__)
// Identical factor arithmetic, with the existing SignalScoreReady=false
// template. No local hardware flags are emitted without matching readers.
__aicore__ inline void PrepareFactorsGlobal(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> alog,AscendC::GlobalTensor<float> dt,
    AscendC::GlobalTensor<bfloat16_t> p,AscendC::GlobalTensor<float> meta,
    GM_ADDR workspace,GM_ADDR flags,uint32_t heads,uint32_t head,uint32_t chunk,uint32_t bank){
    PrepareGatePrefix32(ub,g,beta,alog,dt,chunk*32,head,heads,bank,-5.0F);
    if constexpr(KDA_C32_SCORE_ORDER==0){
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
    AscendC::WriteGmBypassDCache<int32_t>(PcFactorEpochPtr(flags,2*heads*Bands,chunk%4,2*head*Bands),int32_t(chunk/4+1));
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
__aicore__ inline void ProduceVector(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,uint32_t heads,uint32_t chunks){
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes+8*KiB);
    auto indices=ub.GetWithOffset<uint32_t>(2048,UbBytes);AscendC::Duplicate(indices,uint32_t(512),2048);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    for(uint32_t b=0;b<8;++b)for(uint32_t r=0;r<16;++r)indices.SetValue(b*256+r*17,(b*16+r)*4);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    AscendC::GlobalTensor<bfloat16_t> qg,kg,vg,record;AscendC::GlobalTensor<float> gg,bg,ag,dg,meta,score;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));vg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
    GM_ADDR flags=workspace+Flags(heads);
    const uint32_t worker=2*Repair::Group()+AscendC::GetSubBlockIdx();
    for(uint32_t job=worker;job<heads*chunks;job+=40){
        const uint32_t head=job%heads,chunk=job/heads,slot=chunk%4,epoch=chunk/4+1,bank=(job/40)&1U;
        if(chunk>=4)for(uint32_t band=0;band<Bands;++band)PcWaitEpoch(PcFreeEpochPtr(flags,2*heads*Bands,slot,2*(head*Bands+band)),epoch-1);
        GM_ADDR base=workspace+uint64_t(head)*HeadBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*WuRecordBytes));
        meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+4*WuRecordBytes+slot*PcMetadataBytes));
        score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*WuRecordBytes+Score));
        PrepareFactorsGlobal(ub,qg,kg,gg,bg,ag,dg,record,meta,workspace,flags,heads,head,chunk,bank);
        PcWaitEpoch(PcSolveEpochPtr(flags,2*heads*Bands,slot,2*head*Bands+1),epoch);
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
            PrepareMbetaRawV(ub,vg,record,betas,mo,chunk*32,head,heads);

        // OperandReady includes Gamma, original M/A, +/-Mbeta and raw V.
        AscendC::WriteGmBypassDCache<int32_t>(GammaEpoch(workspace,heads,head,slot),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
// State staging is disjoint from the three auxiliary snapshots (0..96KiB).
__aicore__ inline void StateVector(GM_ADDR initial,GM_ADDR workspace,GM_ADDR final,GM_ADDR config,bool exporting){
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const uint32_t heads=uint32_t(cfg->heads);
    const uint32_t group=Repair::Group();if(group<20-heads*Bands)return;
    const uint32_t ordinal=group-(20-heads*Bands),head=ordinal/Bands,band=ordinal%Bands,lane=AscendC::GetSubBlockIdx();
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,48*KiB);
    auto fp=ub.Get<float>();auto bf=ub.GetWithOffset<bfloat16_t>(64*Columns,32*KiB);
    GM_ADDR scratch=workspace+Scratch(heads)+ordinal*RecordBytes;
    AscendC::GlobalTensor<bfloat16_t> gm;gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+State));
    if(!exporting){
        if(cfg->hasInitial){
            AscendC::GlobalTensor<float> ig;ig.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initial+head*64*KiB));
            AscendC::DataCopyParams cp{64,uint16_t(Columns/8),uint16_t((128-Columns)/8),0};AscendC::DataCopy(fp,ig[lane*8192+band*Columns],cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(bf,fp,AscendC::RoundMode::CAST_RINT,64*Columns);
        }else AscendC::Duplicate(bf,static_cast<bfloat16_t>(0),64*Columns);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(gm[lane*64*Columns],bf,64*Columns);
    }else{
        const uint32_t sequences=cfg->reserved?uint32_t(cfg->reserved):1;
        for(uint32_t seq=0;seq<sequences;++seq){
            gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scratch+seq*32*KiB));
            AscendC::DataCopy(bf,gm[lane*64*Columns],64*Columns);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(fp,bf,AscendC::RoundMode::CAST_NONE,64*Columns);
            AscendC::GlobalTensor<float> fg;fg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final+(uint64_t(seq)*heads+head)*64*KiB));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyParams cp{64,uint16_t(Columns/8),0,uint16_t((128-Columns)/8)};AscendC::DataCopy(fg[lane*8192+band*Columns],fp,cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif
#if defined(__DAV_C220_CUBE__)
template<uint32_t Heads>
__aicore__ inline void ScoreJob(GM_ADDR workspace,GM_ADDR flags,uint32_t job,uint32_t ordinal,
    AscendC::LocalTensor<bfloat16_t> nz,AscendC::LocalTensor<bfloat16_t> aa,
    AscendC::LocalTensor<bfloat16_t> bb,AscendC::LocalTensor<float> cc,AscendC::TEventID publish){
    const uint32_t head=job%Heads,chunk=job/Heads,slot=chunk%4,epoch=chunk/4+1,pb=(ordinal&1U)*PFieldBytes/2;
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    GM_ADDR rec=workspace+uint64_t(head)*HeadBytes+slot*WuRecordBytes;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
    PcWaitEpoch(PcFactorEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands),epoch);
    LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
    ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
    AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands+1),int32_t(epoch));
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
template<uint32_t Heads,uint32_t Producers>
__aicore__ inline void ProduceCube(GM_ADDR workspace,uint32_t chunks){
    const uint32_t group=Repair::Group();GM_ADDR flags=workspace+Flags(Heads);
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    auto publish=pipe.AllocEventID<AscendC::HardEvent::FIX_S>();
    AscendC::GlobalTensor<bfloat16_t> record;AscendC::GlobalTensor<float> score;
    for(uint32_t job=group,n=0;job<Heads*chunks;job+=Producers,++n){
        const uint32_t head=job%Heads,chunk=job/Heads,slot=chunk%4,epoch=chunk/4+1,bank=n&1U;
        GM_ADDR rec=workspace+uint64_t(head)*HeadBytes+slot*WuRecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));score.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+Score));
        const uint32_t pb=bank*PFieldBytes/2;
        constexpr bool ahead=KDA_GLOBAL_WU_SCORE_AHEAD && (Producers+Heads-1)/Heads<PcSlots;
        if constexpr(ahead){
            if(n==0)ScoreJob<Heads>(workspace,flags,job,n,nz,aa,bb,cc,publish);
            // The next lease can depend only on a chunk strictly before this
            // current chunk. P>=4H uses the safe serial fallback instead.
            if(job+Producers<Heads*chunks)ScoreJob<Heads>(workspace,flags,job+Producers,n+1,nz,aa,bb,cc,publish);
        }else{
            PcWaitEpoch(PcFactorEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands),epoch);
            LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
            ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],score);
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
            AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands+1),int32_t(epoch));
            AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        }
        PcWaitEpoch(GammaEpoch(workspace,Heads,head,slot),epoch);
        const uint32_t mb=bank*KiB;
        AscendC::GlobalTensor<bfloat16_t> wuW;AscendC::GlobalTensor<float> wuU,dummy;
        wuW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec+WuWField));
        wuU.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+WuUField));dummy.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rec+D));
        AscendC::Nd2NzParams small{};small.ndNum=1;small.nValue=32;small.dValue=32;small.srcDValue=32;small.dstNzNStride=1;small.dstNzC0Stride=32;
        if constexpr(KDA_NATIVE_WU_M_BETA){
            if constexpr(KDA_NATIVE_WU_CUBE_Y){
                AscendC::DataCopy(nz[ML1/2+mb],record[D/2+1024],small);
                AscendC::DataCopy(nz[AL1/2+mb],record[D/2],small);
            }else AscendC::DataCopy(nz[ML1/2+mb],record[D/2],small);
            LoadProjectFactor32(nz[KplusL1/2+pb],record[KplusP/2]);
        }else{
            AscendC::DataCopy(nz[ML1/2+mb],record[MA/2],small);
            LoadProjectFactor32(nz[KplusL1/2+pb],record[D/2]);
        }
        LoadProjectFactor32(nz[CcorrL1/2+pb],record[Ccorr/2]);
        WuProduct32<false>(nz[ML1/2+mb],nz[KplusL1/2+pb],aa,bb,cc[Short1L0C/4],dummy,wuW,true);
        if constexpr(KDA_NATIVE_WU_CUBE_Y){
            AscendC::GlobalTensor<bfloat16_t> ub;ub.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec+WuUField));
            WuProduct32<false>(nz[AL1/2+mb],nz[CcorrL1/2+pb],aa,bb,cc[Short1L0C/4],dummy,ub,true);
        }else WuProduct32(nz[ML1/2+mb],nz[CcorrL1/2+pb],aa,bb,cc[Short1L0C/4],wuU,wuW,false);

        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(static_cast<event_t>(publish));
        AscendC::WriteGmBypassDCache<int32_t>(PcSolveEpochPtr(flags,2*Heads*Bands,slot,2*head*Bands),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
    AscendC::PipeBarrier<PIPE_ALL>();pipe.ReleaseEventID<AscendC::HardEvent::FIX_S>(publish);
}
__aicore__ inline void ConsumeCube(GM_ADDR v,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu)
{
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t heads=uint32_t(cfg->heads),ordinal=Repair::Group()-(20-heads*Bands),head=ordinal/Bands,band=ordinal%Bands,chunks=uint32_t(cfg->chunks);
    const uint32_t sequences=cfg->reserved?uint32_t(cfg->reserved):1;
    const auto* boundaries=reinterpret_cast<const __gm__ uint64_t*>(cu);
    uint32_t sequence=0,endChunk=sequences>1?uint32_t(boundaries[1]/32):chunks;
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
    LoadProjectState128<Columns>(nz[80*KiB/2],state);
    if constexpr(KDA_NATIVE_PACKED_GAMMA){
        AscendC::GlobalTensor<bfloat16_t> zero;zero.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)));
        LoadProjectState128(nz[48*KiB/2],zero);
    }
    if constexpr(KDA_NATIVE_WU_CUBE_Y){
        AscendC::GlobalTensor<bfloat16_t> eye;eye.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+Identity(heads)+32*KiB));
        AscendC::Nd2NzParams p{};p.ndNum=1;p.nValue=32;p.dValue=32;p.srcDValue=32;p.dstNzNStride=1;p.dstNzC0Stride=32;
        AscendC::DataCopy(nz[24*KiB/2],eye,p);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<32,32>(aa[24*KiB/2],nz[24*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
    }
    for(uint32_t chunk=0;chunk<chunks;++chunk){
        const bool reset=chunk>0 && chunk==endChunk;
        if(reset){++sequence;endChunk=uint32_t(boundaries[sequence+1]/32);}
        const bool sequenceEnd=chunk+1==endChunk;
        const uint32_t slot=chunk%4,epoch=chunk/4+1,owner=((chunk*heads+head)/(20-heads*Bands))&1U;
        GM_ADDR rec=workspace+uint64_t(head)*HeadBytes+slot*WuRecordBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec));
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        // Factors can protect Q/Gamma preparation, but never the W/U reads.
        if constexpr(KDA_NATIVE_WU_EARLY_PROJECT)PcWaitEpoch(PcFactorEpochPtr(flags,2*heads*Bands,slot,2*head*Bands),epoch);
        else PcWaitEpoch(PcSolveEpochPtr(flags,2*heads*Bands,slot,2*head*Bands),epoch);
        if constexpr(KDA_NATIVE_TRACE)wf+=AscendC::GetSystemCycle()-at;
        const uint32_t oldH=(80+32*(chunk&1U))*KiB/2,newH=(112-32*(chunk&1U))*KiB/2;
        if(reset)LoadProjectState128<Columns>(nz[oldH],state);
        AscendC::MmadParams mm{};mm.m=32;mm.n=Columns;mm.k=128;mm.cmatrixInitVal=true;
        if constexpr(KDA_NATIVE_WU_EARLY_PROJECT){
            // E and Gamma*H need only the original factor/Gamma publications.
            // H stays in L0B; aa[0] is disjoint from E's aa[8K] and Gamma's
            // aa[32K], so the later W load overwrites no in-flight operand.
            LoadProjectFactor32(nz[8*KiB/2],record[QplusP/2]);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
            BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[oldH]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
            AscendC::Mmad(cc,aa[8*KiB/2],bb,mm);
            PcWaitEpoch(GammaEpoch(workspace,heads,head,slot),epoch);
            AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],record[State/2],diag);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
            BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
            mm.m=128;AscendC::Mmad(cc[64*KiB/4],aa[32*KiB/2],bb,mm);
            // Only ProductsReady, published by producer FIX_S, permits W.
            PcWaitEpoch(PcSolveEpochPtr(flags,2*heads,slot,2*head+owner),epoch);
            LoadProjectFactor32(nz,record[WuWField/2]);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
            BulkLeft<32,128>(aa,nz);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
            mm.m=32;AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
            auto p=AscendC::FixpipeParamsV220(Columns,32,32,Columns,false);p.quantPre=QuantMode_t::NoQuant;
            AscendC::Fixpipe<float,float,ProjectNdOutput>(df,cc[32*KiB/4],p);
            // This flag also proves U is ready to both AIV readers.
        }else{
        LoadProjectFactor32(nz,record[WuWField/2]);LoadProjectFactor32(nz[8*KiB/2],record[QplusP/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<32,128>(aa,nz);BulkLeft<32,128>(aa[8*KiB/2],nz[8*KiB/2]);BulkRight<128,Columns>(bb,nz[oldH]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        AscendC::Mmad(cc[32*KiB/4],aa,bb,mm);
        if constexpr(!KDA_NATIVE_WU_CUBE_Y){
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
            auto p=AscendC::FixpipeParamsV220(Columns,32,32,Columns,false);
            if constexpr(KDA_D_BRIDGE_BF16){p.quantPre=QuantMode_t::F322BF16;AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(dbf,cc[32*KiB/4],p);}
            else {p.quantPre=QuantMode_t::NoQuant;AscendC::Fixpipe<float,float,ProjectNdOutput>(df,cc[32*KiB/4],p);}
        }
        AscendC::Mmad(cc,aa[8*KiB/2],bb,mm);
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        // Late projection acquired the producer's final ProductsReady, whose
        // owner cannot post W/U input before its Gamma/M/A retirement.
        if constexpr(!KDA_NATIVE_MERGED_READY && !KDA_NATIVE_WU_PRUNE_READY)PcWaitEpoch(GammaEpoch(workspace,heads,head,slot),epoch);
        if constexpr(KDA_NATIVE_TRACE)wg+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_PACKED_GAMMA){
            // Eight 16x16 diagonal NZ fractals; off-diagonal L1 initialized once.
            AscendC::DataCopyParams diag{8,16,0,128};AscendC::DataCopy(nz[48*KiB/2],record[State/2],diag);
        }else LoadProjectState128(nz[48*KiB/2],record[State/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkLeft<128,128>(aa[32*KiB/2],nz[48*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        mm.m=128;AscendC::Mmad(cc[64*KiB/4],aa[32*KiB/2],bb,mm);
        }
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        // Both order variants already acquired this same ProductsReady:
        // at loop entry (late) or immediately before the W load (early).
        if constexpr(!KDA_NATIVE_WU_PRUNE_READY)PcWaitEpoch(PcSolveEpochPtr(flags,2*heads*Bands,slot,2*head*Bands),epoch);
        if constexpr(KDA_NATIVE_TRACE)ws+=AscendC::GetSystemCycle()-at;
        if constexpr(KDA_NATIVE_TRACE)at=AscendC::GetSystemCycle();
        if constexpr(KDA_NATIVE_TRACE){AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));wc+=AscendC::GetSystemCycle()-at;}
        LoadProjectFactor32(nz[16*KiB/2],record[KresP/2]);
        if constexpr(KDA_NATIVE_WU_CUBE_Y){
            AscendC::Nd2NzParams u{};u.ndNum=1;u.nValue=32;u.dValue=Columns;u.srcDValue=128;u.dstNzNStride=1;u.dstNzC0Stride=32;
            AscendC::DataCopy(nz[32*KiB/2],record[WuUField/2+band*Columns],u);
        }
        else LoadProjectFactor32<Columns>(nz[40*KiB/2],corr);
        AscendC::Nd2NzParams ma{};ma.ndNum=1;ma.nValue=32;ma.dValue=32;ma.srcDValue=32;ma.dstNzNStride=1;ma.dstNzC0Stride=32;
        AscendC::DataCopy(nz[26*KiB/2],record[MA/2+1024],ma);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(static_cast<event_t>(e.gm));
        BulkDeltaLeft(aa[16*KiB/2],nz[16*KiB/2]);BulkLeft<32,32>(aa[26*KiB/2],nz[26*KiB/2]);
        if constexpr(KDA_NATIVE_WU_CUBE_Y)BulkRight<32,Columns>(bb[32*KiB/2],nz[32*KiB/2]);
        else BulkRight<32,Columns>(bb[40*KiB/2],nz[40*KiB/2]);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        // In direct-Y mode, Y-ready proves both AIV U readers retired;
        // Cube-Y has no AIV record readers. All AIC record
        // reads precede this MTE2_S; the remaining recurrence uses only L0/L1.
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(static_cast<event_t>(readsRetired));
        // This AIC is the sole final reader/releaser of the complete record.
        // Corr-ready already joins both AIV readers; a mirrored Free is optional.
        for(uint32_t lane=0;lane<2;lane+=(KDA_NATIVE_SINGLE_FREE?2:1))AscendC::WriteGmBypassDCache<int32_t>(PcFreeEpochPtr(flags,2*heads*Bands,slot,2*ordinal+lane),int32_t(epoch));
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        mm.k=32;
        if constexpr(KDA_NATIVE_WU_CUBE_Y){
            // C holds Wn*H. Add exact I32*Ub without a D/Y GM bridge.
            mm.m=32;mm.cmatrixInitVal=false;AscendC::Mmad(cc[32*KiB/4],aa[24*KiB/2],bb[32*KiB/2],mm);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
            auto y=AscendC::FixpipeParamsV220(Columns,32,32,32,false);y.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(nz[40*KiB/2],cc[32*KiB/4],y);
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localRead));
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(static_cast<event_t>(localWrite));
            BulkRight<32,Columns>(bb[40*KiB/2],nz[40*KiB/2]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
        }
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
    if constexpr(KDA_NATIVE_TRACE){Trace(workspace,heads,0,AscendC::GetSystemCycle()-begin);Trace(workspace,heads,1,wf);Trace(workspace,heads,2,wg);Trace(workspace,heads,3,ws);Trace(workspace,heads,4,wc);}
    e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(localRead);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(localWrite);pipe.ReleaseEventID<AscendC::HardEvent::MTE2_S>(readsRetired);
}
#endif
__aicore__ inline void Run(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,GM_ADDR dt,
    GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,GM_ADDR final,GM_ADDR config,GM_ADDR cu){
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const uint32_t heads=uint32_t(cfg->heads);
    NativeWuResident::Initialize(workspace,heads);
#if defined(__DAV_C220_VEC__)
    StateVector(initial,workspace,final,config,false);
#endif
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    if(Repair::Group()<20-heads*Bands){
        if(heads==4)ProduceCube<4,20-4*Bands>(workspace,uint32_t(cfg->chunks));
        else ProduceCube<8,20-8*Bands>(workspace,uint32_t(cfg->chunks));
    }else ConsumeCube(v,initial,workspace,output,final,config,cu);
#elif defined(__DAV_C220_VEC__)
    ProduceVector(q,k,v,g,beta,alog,dt,workspace,heads,uint32_t(cfg->chunks));
#endif
    // Only the correctness/explicit auxiliary interface requires final export.
    // Model export=false has neither an auxiliary write nor this barrier.
    if(cfg->exportState){
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        StateVector(initial,workspace,final,config,true);
#endif
    }
}
}
