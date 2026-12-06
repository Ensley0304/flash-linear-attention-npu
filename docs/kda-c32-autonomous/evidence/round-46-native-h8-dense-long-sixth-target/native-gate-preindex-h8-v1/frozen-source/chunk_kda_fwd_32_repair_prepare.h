// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_32_pc.h"
#include "chunk_kda_fwd_32_repair_contract.h"
namespace KdaForward::Arch22::Chunk32::Repair {
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PrepareJob(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> q,AscendC::GlobalTensor<bfloat16_t> k,
    AscendC::GlobalTensor<float> g,AscendC::GlobalTensor<float> beta,
    AscendC::GlobalTensor<float> alog,AscendC::GlobalTensor<float> dt,
    GM_ADDR workspace,GM_ADDR flags,uint32_t group,uint32_t lane,uint32_t ordinal,
    uint32_t heads,float scale,float lower)
{
    const uint32_t linear=group+Groups*ordinal,head=linear%heads,chunk=linear/heads;
    const uint32_t slot=ordinal%PcSlots;
    GM_ADDR base=workspace+group*PcHeadBytes;
    AscendC::GlobalTensor<bfloat16_t> record;
    AscendC::GlobalTensor<float> metadata;
    record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));
    metadata.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+PcSlots*RecordBytes+slot*PcMetadataBytes));
    PcPrepareOwnedFactors(ub,q,k,g,beta,alog,dt,record,metadata,flags,Groups*2,
        group*2+lane,slot,chunk*Chunk,head,heads,ordinal&1U,ordinal/PcSlots+1,
        VecReadyFlag(ordinal,0),scale,lower);
}
#endif
__aicore__ inline void PrepareAll(GM_ADDR q,GM_ADDR k,GM_ADDR g,GM_ADDR beta,
    GM_ADDR alog,GM_ADDR dt,GM_ADDR workspace,GM_ADDR factors,GM_ADDR config)
{
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t group=Group(),heads=uint32_t(cfg->heads);
    const uint32_t total=uint32_t(cfg->chunks)*heads;
    const uint32_t jobs=(total+Groups-1-group)/Groups;
    GM_ADDR flags=workspace+Groups*PcHeadBytes;
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> record;
    AscendC::GlobalTensor<float> scores;
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,8*KiB);
    pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();
    auto cc=l0c.Get<float>();
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes);
    AscendC::GlobalTensor<bfloat16_t> qg,kg;
    AscendC::GlobalTensor<float> gg,bg,ag,dg;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));
    kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog));
    dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt));
#endif
    for(uint32_t n=0;n<jobs;++n) {
        const uint32_t linear=group+Groups*n,slot=n%PcSlots,bank=n&1U;
        GM_ADDR base=workspace+group*PcHeadBytes;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+slot*RecordBytes));
        scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+slot*RecordBytes+Score));
#if defined(__DAV_C220_CUBE__)
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VecReadyFlag(n,0));
        const uint32_t pb=bank*PFieldBytes/2;
        LoadScoreFactor32(nz[QscoreL1/2+pb],record[QscoreP/2]);
        LoadScoreFactor32(nz[KscorePlusL1/2+pb],record[KscorePlusP/2]);
        LoadScoreFactor32(nz[KscoreMinusL1/2+pb],record[KscoreMinusP/2]);
        ComputeScoreTriangular32(nz[QscoreL1/2+pb],nz[KscorePlusL1/2+pb],
            nz[KscoreMinusL1/2+pb],aa,bb,cc[Short0L0C/4],scores);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CubeReadyFlag(n,0));
#elif defined(__DAV_C220_VEC__)
        const bool owner=lane==bank;
        if(n==0) {
            if(owner)PrepareJob(ub,qg,kg,gg,bg,ag,dg,workspace,flags,group,lane,0,heads,0.08837890625F,-5.0F);
            else AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(0,0));
        }
        if(owner && n+1<jobs)AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VecReadyFlag(n+1,0));
        if(!owner && n+1<jobs)PrepareJob(ub,qg,kg,gg,bg,ag,dg,workspace,flags,group,lane,n+1,heads,0.08837890625F,-5.0F);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CubeReadyFlag(n,0));
        if(owner) {
            constexpr uint32_t W=WorkUb;
            auto betas=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
            auto score=ub.GetWithOffset<float>(2048,W),inverse=ub.GetWithOffset<float>(1024,W+8*KiB);
            auto lower=ub.GetWithOffset<float>(1024,W+12*KiB),neg=ub.GetWithOffset<float>(32,W+16*KiB);
            auto row=ub.GetWithOffset<float>(32,W+16*KiB+128);
            auto index=ub.GetWithOffset<int32_t>(32,W+16*KiB+256),indices=ub.GetWithOffset<int32_t>(1024,W+20*KiB);
            auto gathered=ub.GetWithOffset<float>(1024,W+24*KiB),coeff=ub.GetWithOffset<float>(7936,W+28*KiB);
            auto mo=ub.GetWithOffset<bfloat16_t>(1024,W+60*KiB),ao=ub.GetWithOffset<bfloat16_t>(1024,W+62*KiB);
            AscendC::DataCopy(score,scores,2048);
            SolveScore32(score,betas,inverse,lower,coeff,row,index,indices,gathered,neg,mo,ao);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(record[MA/2],mo,1024);AscendC::DataCopy(record[MA/2+1024],ao,1024);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::GlobalTensor<bfloat16_t> saved;
            saved.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(factors+uint64_t(linear)*FactorBytes));
            // Stream Qplus/Kplus/Kres/M/A as one aligned payload, then metadata.
            auto copy=ub.GetWithOffset<bfloat16_t>(14*KiB,W);
            AscendC::DataCopy(copy,record[QplusP/2],14*KiB);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
            AscendC::DataCopy(saved,copy,14*KiB);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::GlobalTensor<bfloat16_t> meta;
            meta.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+PcSlots*RecordBytes+slot*PcMetadataBytes));
            AscendC::DataCopy(copy,meta,320);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
            AscendC::DataCopy(saved[Meta/2],copy,320);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
}
