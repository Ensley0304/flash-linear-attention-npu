// Adapted leaf scheduling from read-only CP B0 segment, SHA256
// 400debea16511bff603b9ce85c508f5d07bce7729af2aad22f5a66e958f04205.
// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_32_repair_contract.h"
#include "chunk_kda_fwd_32_slots.h"
#include "chunk_kda_fwd_32_update.h"
namespace KdaForward::Arch22::Chunk32::Repair {
template<bool Speculate,bool DBf16,bool EarlyGamma,bool DeltaBf16>
__aicore__ inline void SegmentPass(GM_ADDR factors,GM_ADDR values,GM_ADDR initial,
    GM_ADDR workspace,GM_ADDR output,GM_ADDR config,uint32_t jobIndex) {
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t group=Group();
    const __gm__ Job& job=cfg->job[jobIndex];
    GM_ADDR scratch=workspace+ScratchOffset;
    GM_ADDR final=workspace+FinalOffset;
    GM_ADDR checkpoint=workspace+CheckOffset+uint64_t(jobIndex)*Checks*StateBytes;
    auto status=reinterpret_cast<__gm__ int32_t*>(workspace+DecisionOffset+group*384);
    uint32_t checkIndex=0;
    const uint32_t head=uint32_t(job.head),heads=uint32_t(cfg->heads);
    const uint32_t count=uint32_t(job.end-job.begin);
    GM_ADDR rec=scratch+uint64_t(group)*RecordBytes;
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> state,corr;
    AscendC::GlobalTensor<typename Bridge<DBf16>::Type> d;
    AscendC::GlobalTensor<typename Bridge<DeltaBf16>::Type> delta;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec+State));
    corr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rec+Ccorr));
    d.SetGlobalBuffer(reinterpret_cast<__gm__ typename Bridge<DBf16>::Type*>(rec+D));
    delta.SetGlobalBuffer(reinterpret_cast<__gm__ typename Bridge<DeltaBf16>::Type*>(rec+Delta));
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,SlotsL0ABytes);
    pipe.InitBuffer(l0b,SlotsL0BBytes);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>();
    ConsumerL0Slots stages;stages.Init(l0a.Get<bfloat16_t>(),l0b.Get<bfloat16_t>(),l0c.Get<float>());
    stages.BeginTask();
    AscendC::GlobalTensor<bfloat16_t> f,out;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    for(uint32_t j=0;j<count;++j) {
        const uint32_t chunk=uint32_t(job.begin)+j,bank=j&1U,pb=bank*4096,cb=bank*4096,mb=bank*1024;
        f.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(factors+
            (uint64_t(chunk)*heads+head)*FactorBytes));
        // Both AIVs have written initial/previous state before this credit.
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VReady(j,0));
        LoadProjectFactor32(nz[KplusL1/2+pb],f[8*KiB/2]);
        LoadProjectFactor32(nz[KresL1/2+pb],f[16*KiB/2]);
        LoadProjectFactor32(nz[QplusL1/2+pb],f[0]);
        LoadProjectState128(nz[StateL1/2+bank*16384],state);
        stages.LoadD<128>(nz[KplusL1/2+pb],nz[StateL1/2+bank*16384]);
        stages.IssueD<128,true>(d);
        stages.PreloadKres(nz[KresL1/2+pb]);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CReady(j,0));
        stages.IssueE<128>(nz[QplusL1/2+pb],bank);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(VReady(j,1));
        AscendC::Nd2NzParams ma{};ma.ndNum=1;ma.nValue=32;ma.dValue=32;
        ma.srcDValue=32;ma.dstNzNStride=1;ma.dstNzC0Stride=32;
        AscendC::DataCopy(nz[ML1/2+mb],f[24*KiB/2],ma);
        AscendC::DataCopy(nz[AL1/2+mb],f[26*KiB/2],ma);
        LoadProjectFactor32(nz[CcorrL1/2+cb],corr);
        stages.LoadY<128>(nz[ML1/2+mb],nz[CcorrL1/2+cb]);
        stages.IssueY<128,true>(nz[YL1/2+cb]);
        stages.IssueDelta<128>(nz[YL1/2+cb],delta,bank);
        // Current Delta is published before any future factor acquisition.
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(CReady(j,1));
        stages.IssueOutput<128>(nz[AL1/2+mb],
            out[job.reserved+(uint64_t(chunk)*32*heads+head)*128],heads*128,bank,chunk);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(HReady(j));
        if constexpr(!Speculate) {
            if(checkIndex<Checks && j+1==(1U<<checkIndex)) {
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(6);
                const bool same=AscendC::ReadGmBypassDCache<int32_t>(status)==1 &&
                    AscendC::ReadGmBypassDCache<int32_t>(status+32)==1;
                AscendC::WriteGmBypassDCache<int32_t>(status+64,same?1:0);
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(7);
                ++checkIndex;
                if(same)break;
            }
        }
    }
    stages.EndTask();stages.Release();
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();
    if(!Speculate && lane==0)AscendC::WriteGmBypassDCache<int32_t>(status+65,-1);
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,UbBytes);
    auto state0=ub.GetWithOffset<bfloat16_t>(8192,StateUb);
    auto tmp=ub.GetWithOffset<float>(8192,WorkUb);
    AscendC::GlobalTensor<float> ini,fin;
    if constexpr(!Speculate) ini.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final+job.previous*65536));
    else ini.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(initial+job.head*65536));
    fin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(final+jobIndex*65536));
    if(!Speculate || (job.initialKind==1 && cfg->hasInitial)) {
        AscendC::DataCopy(tmp,ini[lane*8192],8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Cast(state0,tmp,AscendC::RoundMode::CAST_RINT,8192);
    } else AscendC::Duplicate(state0,static_cast<bfloat16_t>(0),8192);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(state[lane*8192],state0,8192);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::GlobalTensor<bfloat16_t> v;
    v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(values));
    for(uint32_t j=0;j<count;++j) {
        const uint32_t chunk=uint32_t(job.begin)+j,bank=j&1U;
        AscendC::GlobalTensor<float> meta;
        meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(factors+
            (uint64_t(chunk)*heads+head)*FactorBytes+Meta));
        auto beta=ub.GetWithOffset<float>(32,MetadataUb+bank*2048);
        auto gamma=ub.GetWithOffset<float>(128,MetadataUb+bank*2048+128);
        AscendC::DataCopy(beta[lane*16],meta[lane*16],16);
        AscendC::DataCopy(gamma[lane*64],meta[32+lane*64],64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VReady(j,0));
        auto vals=ub.GetWithOffset<bfloat16_t>(2048,VUb);
        AscendC::DataCopyParams rows{16,8,static_cast<uint16_t>((heads-1)*8),0};
        AscendC::DataCopy(vals,v[(uint64_t(chunk)*32*heads+lane*16*heads+head)*128],rows);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CReady(j,0));
        auto dl=ub.GetWithOffset<float>(2048,WorkUb);
        auto w4=ub.GetWithOffset<float>(2048,WorkUb+8192);
        auto co=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+16384);
        auto rows4=ub.GetWithOffset<float>(128,WorkUb+20480);
        if constexpr(DBf16) {
            auto di=ub.GetWithOffset<bfloat16_t>(2048,WorkUb+WorkSlotBytes);
            AscendC::DataCopy(di,d[lane*2048],2048);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(dl,di,AscendC::RoundMode::CAST_NONE,2048);AscendC::PipeBarrier<PIPE_V>();
        } else AscendC::DataCopy(dl,d[lane*2048],2048);
        CorrectValues16Batch128(vals,dl,beta[lane*16],w4,rows4,co);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(corr[lane*2048],co,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(VReady(j,1));
        auto old=ub.GetWithOffset<bfloat16_t>(8192,bank*16384);
        auto next=ub.GetWithOffset<bfloat16_t>(8192,(bank^1U)*16384);
        auto de=ub.GetWithOffset<float>(8192,WorkUb);
        auto w7=ub.GetWithOffset<float>(8192,WorkUb+32768);
        auto rows7=ub.GetWithOffset<float>(512,WorkUb+65536);
        if constexpr(EarlyGamma)PrepareScaledState64(old,gamma[lane*64],w7,rows7);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(CReady(j,1));
        if constexpr(DeltaBf16) {
            auto di=ub.GetWithOffset<bfloat16_t>(8192,WorkUb+WorkSlotBytes);
            AscendC::DataCopy(di,delta[lane*8192],8192);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(de,di,AscendC::RoundMode::CAST_NONE,8192);AscendC::PipeBarrier<PIPE_V>();
        } else AscendC::DataCopy(de,delta[lane*8192],8192);
        if constexpr(EarlyGamma) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            FinishState64(de,w7,next);
        } else UpdateState64(old,de,gamma[lane*64],w7,rows7,next);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(state[lane*8192],next,8192);
        // True retirement protects both the next chunk and the scratch aliases.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(HReady(j));
        bool matched=false;
        if(checkIndex<Checks && j+1==(1U<<checkIndex)) {
            AscendC::GlobalTensor<bfloat16_t> saved;
            saved.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(checkpoint+checkIndex*StateBytes));
            if constexpr(Speculate) {
                AscendC::DataCopy(saved[lane*8192],next,8192);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            } else {
                auto copy=ub.GetWithOffset<bfloat16_t>(8192,WorkUb+68*KiB);
                auto diff=ub.GetWithOffset<uint16_t>(8192,WorkUb+84*KiB);
                auto partial=ub.GetWithOffset<float>(128,WorkUb+64*KiB);
                AscendC::DataCopy(copy,saved[lane*8192],8192);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::Xor(diff,next.ReinterpretCast<uint16_t>(),copy.ReinterpretCast<uint16_t>(),8192);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(de,diff.ReinterpretCast<int16_t>(),AscendC::RoundMode::CAST_NONE,8192);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Abs(de,de,8192);AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(partial,de,64,128,1,1,8);AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(w7,partial,64,2,1,1,8);AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                const bool same=w7.GetValue(0)==0.0f && w7.GetValue(1)==0.0f;
                AscendC::WriteGmBypassDCache<int32_t>(status+lane*32,same?1:0);
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(6);
                AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(7);
                matched=AscendC::ReadGmBypassDCache<int32_t>(status+64)==1;
            }
            ++checkIndex;
        }
        if(matched) {
            if(lane==0)AscendC::WriteGmBypassDCache<int32_t>(status+65,int32_t(j+1));
            break;
        }
        if(j+1==count) {
            AscendC::Cast(w7,next,AscendC::RoundMode::CAST_NONE,8192);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(fin[lane*8192],w7,8192);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}
}
