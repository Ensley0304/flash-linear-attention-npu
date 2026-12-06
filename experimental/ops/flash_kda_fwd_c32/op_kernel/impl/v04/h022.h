#pragma once
#if defined(FLC32V04_KDA_SUPPLY_TRACE)
#include "kernel_operator.h"
#include "h011.h"
namespace FLC32V04_KdaForward::FLC32V04_Arch22::FLC32V04_Chunk32 {
// One pending prepared job per producer AIV, retained until that lane solves it.
// Independent second trace tail; dump occurs AFTER solve epoch publication.
struct SupplyTrace {
    uint32_t data[32]{};bool active=false;uint32_t sample=5;
    GM_ADDR target{};AscendC::TEventID vecDone{};
    __aicore__ inline void Begin(GM_ADDR tail,uint32_t seq,uint32_t head,uint32_t group,
        uint32_t lane,uint32_t chunk,uint32_t heads,uint32_t blocks) {
#if defined(FLC32V04_KDA_FIXED_PREPARE_TRACE)
        sample=chunk==8?0U:chunk==9?1U:chunk==128?2U:chunk==129?3U:5U;
#else
        sample=chunk==8?0U:chunk==128?1U:chunk==512?2U:chunk==2048?3U:5U;
#endif
        active=sample<4;if(!active)return;
        for(uint32_t i=0;i<32;++i)data[i]=0;
        data[0]=0x53555050;data[1]=seq;data[2]=head;data[3]=chunk;data[4]=group;data[5]=lane;
        const uint64_t record=(((uint64_t(seq)*heads+head)*blocks+group)*3+lane+1)*5+sample;
        target=tail+record*1024;
        vecDone=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_S>();
    }
    __aicore__ inline void Mark(uint32_t field) {if(active)data[field]=uint32_t(AscendC::GetSystemCycle());}
    __aicore__ inline void VectorDone(uint32_t field) {
        if(!active)return;
        AscendC::SetFlag<AscendC::HardEvent::V_S>(vecDone);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(vecDone);Mark(field);
    }
    __aicore__ inline void Store(AscendC::TBuf<AscendC::TPosition::VECCALC> &ub) {
        if(!active)return;
        auto staging=ub.GetWithOffset<uint32_t>(32,WorkUb+132*KiB);
        for(uint32_t i=0;i<32;++i)staging.SetValue(i,data[i]);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::GlobalTensor<uint32_t> out;out.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(target));
        AscendC::DataCopy(out,staging,32);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_S>(vecDone);active=false;
    }
};
}
#endif
