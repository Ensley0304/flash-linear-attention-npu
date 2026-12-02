// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Diagnostic only: one MIX launch, 16 resident groups, four independent
// four-group state rings. This is not a C32 forward implementation.
#include "kernel_operator.h"

#ifndef KDA_RING_CHUNKS
#define KDA_RING_CHUNKS 4096
#endif
#ifndef KDA_RING_WORDS
#define KDA_RING_WORDS 4096
#endif

extern "C" __global__ __aicore__ void chunk_kda_fwd_c32_ib_ring_mix_probe(
    GM_ADDR syncFlags, GM_ADDR stateStorage, GM_ADDR results)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::TPipe pipe;
#if defined(__DAV_C220_VEC__)
    constexpr uint32_t heads=4, groupsPerHead=4, chunksPerHead=KDA_RING_CHUNKS;
    constexpr uint32_t words=KDA_RING_WORDS, lanes=2;
    const uint32_t index=AscendC::GetBlockIdx();
    const uint32_t task=index/lanes;
    const uint32_t lane=AscendC::GetSubBlockIdx();
    const uint32_t head=task/groupsPerHead;
    const uint32_t group=task%groupsPerHead;
    const uint32_t previous=((head*groupsPerHead+
        (group+groupsPerHead-1)%groupsPerHead)*lanes+lane);
    const uint32_t next=((head*groupsPerHead+
        (group+1)%groupsPerHead)*lanes+lane);
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub,17*1024);
    auto value=ub.GetWithOffset<int32_t>(words,0);
    auto zero=ub.GetWithOffset<int32_t>(8,16*1024);
    auto syncUb=ub.GetWithOffset<int32_t>(8,16*1024+32);
    AscendC::GlobalTensor<int32_t> flags,state,answer;
    flags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(syncFlags));
    state.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(stateStorage));
    answer.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(results));
    // IBSet requires zero-initialized GM flags. Each lane owns one 32-byte
    // target flag; the all-MIX barrier publishes every initialization.
    AscendC::Duplicate(zero,0,8);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(flags[index*8],zero,8);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#endif
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
    for(uint32_t iteration=0;
        iteration<(chunksPerHead+groupsPerHead-1)/groupsPerHead;++iteration) {
        const uint32_t chunk=iteration*groupsPerHead+group;
        if(chunk>=chunksPerHead)break;
        if(chunk==0) {
            AscendC::Duplicate(value,0,words);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        } else {
            AscendC::IBWait<false>(flags,syncUb,index,0);
            AscendC::DataCopy(value,state[previous*words],words);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        }
        const int32_t nextValue=value.GetValue(0)+1;
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::Duplicate(value,nextValue,words);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(state[index*words],value,words);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        if(chunk+1<chunksPerHead)
            AscendC::IBSet<false>(flags,syncUb,next,0);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    auto debug=ub.GetWithOffset<int32_t>(8,16*1024+64);
    debug.SetValue(0,chunksPerHead==0 ? 1000+index : value.GetValue(0));
    debug.SetValue(1,index);
    debug.SetValue(2,AscendC::GetBlockNum());
    debug.SetValue(3,AscendC::GetSubBlockIdx());
    debug.SetValue(4,AscendC::GetSubBlockNum());
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::DataCopy(answer[index*8],debug,8);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#endif
    AscendC::SyncAll<false>();
}
