// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Diagnostic only: eight producer/consumer MIX pairs, four GM slots/head,
// two IB event IDs, three variable-length sequence epochs, one launch.
#include "kernel_operator.h"

#ifndef KDA_PC_WORDS
#define KDA_PC_WORDS 4096
#endif
#ifndef KDA_PC_CHUNKS0
#define KDA_PC_CHUNKS0 512
#define KDA_PC_CHUNKS1 1024
#define KDA_PC_CHUNKS2 2560
#endif
#ifndef KDA_PC_SLOT_FLAGS
#define KDA_PC_SLOT_FLAGS 1
#endif

extern "C" __global__ __aicore__ void chunk_kda_fwd_c32_pc_credit_mix_probe(
    GM_ADDR syncFlags, GM_ADDR records, GM_ADDR results)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::TPipe pipe;
#if defined(__DAV_C220_VEC__)
    constexpr uint32_t heads=8, lanes=2, slots=4, words=KDA_PC_WORDS;
    constexpr uint32_t aivCount=heads*2*lanes;
    const uint32_t index=AscendC::GetBlockIdx();
    const uint32_t task=index/lanes;
    const uint32_t head=task/2;
    const uint32_t role=task&1; // 0 producer, 1 consumer
    const uint32_t lane=AscendC::GetSubBlockIdx();
    const uint32_t peer=index+(role==0 ? lanes : -int32_t(lanes));
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub,17*1024);
    auto value=ub.GetWithOffset<int32_t>(words,0);
    auto zero=ub.GetWithOffset<int32_t>(8,16*1024);
    auto syncUb=ub.GetWithOffset<int32_t>(8,16*1024+32);
    auto debug=ub.GetWithOffset<int32_t>(8,16*1024+64);
    AscendC::GlobalTensor<int32_t> flags,ring,answer;
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(syncFlags));
    ring.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(records));
    answer.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(results));
    uint32_t failures=0,observed=0;
#endif
    constexpr uint32_t chunks[3]={
        KDA_PC_CHUNKS0,KDA_PC_CHUNKS1,KDA_PC_CHUNKS2};
    for(uint32_t seq=0;seq<3;++seq) {
#if defined(__DAV_C220_VEC__)
        // Each AIV initializes only the two flags of which it is the target.
        AscendC::Duplicate(zero,0,8);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
#if KDA_PC_SLOT_FLAGS
        for(uint32_t slot=0;slot<2*slots;++slot)
            AscendC::DataCopy(flags[(slot*aivCount+index)*8],zero,8);
#else
        AscendC::DataCopy(flags[index*8],zero,8);
        AscendC::DataCopy(flags[(aivCount+index)*8],zero,8);
#endif
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#endif
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
        for(uint32_t j=0;j<chunks[seq];++j) {
            const uint32_t slot=j%slots;
            const uint32_t offset=(head*slots+slot)*lanes*words+lane*words;
#if KDA_PC_SLOT_FLAGS
            AscendC::GlobalTensor<int32_t> readyFlags,freeFlags;
            readyFlags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                syncFlags+slot*aivCount*8*sizeof(int32_t)));
            freeFlags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                syncFlags+(slots+slot)*aivCount*8*sizeof(int32_t)));
#endif
            if(role==0) {
                if(j>=slots)
#if KDA_PC_SLOT_FLAGS
                    AscendC::IBWait<false>(freeFlags,syncUb,index,0);
#else
                    AscendC::IBWait<false>(flags,syncUb,index,1); // FREE(j-4)
#endif
                const int32_t marker=int32_t(seq*10000+j+1);
                AscendC::Duplicate(value,marker,words);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopy(ring[offset],value,words);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#if KDA_PC_SLOT_FLAGS
                AscendC::IBSet<false>(readyFlags,syncUb,peer,0);
#else
                AscendC::IBSet<false>(flags,syncUb,peer,0);
#endif
            } else {
#if KDA_PC_SLOT_FLAGS
                AscendC::IBWait<false>(readyFlags,syncUb,index,0);
#else
                AscendC::IBWait<false>(flags,syncUb,index,0);
#endif
                AscendC::DataCopy(value,ring[offset],words);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
                const int32_t expected=int32_t(seq*10000+j+1);
                if(value.GetValue(0)!=expected ||
                   value.GetValue(words-1)!=expected)++failures;
                observed=expected;
                // Once j is read, j-1 has no reader, including next-state S3.
                if(j>=1 && j-1+slots<chunks[seq]) {
#if KDA_PC_SLOT_FLAGS
                    AscendC::GlobalTensor<int32_t> previousFree;
                    const uint32_t previousSlot=(j-1)%slots;
                    previousFree.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(
                        syncFlags+(slots+previousSlot)*aivCount*8*sizeof(int32_t)));
                    AscendC::IBSet<false>(previousFree,syncUb,peer,0);
#else
                    AscendC::IBSet<false>(flags,syncUb,peer,1); // FREE(j-1)
#endif
                }
            }
        }
#endif
        AscendC::SyncAll<false>();
    }
#if defined(__DAV_C220_VEC__)
    debug.SetValue(0,int32_t(failures));
    debug.SetValue(1,int32_t(observed));
    debug.SetValue(2,int32_t(index));
    debug.SetValue(3,int32_t(role));
    debug.SetValue(4,int32_t(AscendC::GetBlockNum()));
    debug.SetValue(5,int32_t(AscendC::GetSubBlockNum()));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::DataCopy(answer[index*8],debug,8);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#endif
    AscendC::SyncAll<false>();
}
