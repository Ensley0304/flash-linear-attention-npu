#pragma once
// Private G4 phase diagnostic. GM-only, masked stores preserve prepare/S2 fields
// written separately by the same physical owner. No mathematical scratch.
#if defined(FLC32V05_KDA_G4_TRACE)
namespace FLC32V05_KdaForward::FLC32V05_Arch22::FLC32V05_Chunk32 {
struct G4PhaseTrace {
    uint32_t words[64]{};uint64_t touched=0xffff;uint32_t sample=9;
    GM_ADDR tail=nullptr;uint32_t heads=0,blocks=0;
    AscendC::TEventID vec{};
    __aicore__ inline G4PhaseTrace() = default;
    __aicore__ inline void Begin(GM_ADDR dst,uint32_t seq,uint32_t head,
        uint32_t group,uint32_t lane,uint32_t chunk,uint32_t chunks,uint32_t h,uint32_t b) {
        tail=dst;heads=h;blocks=b;touched=0xffff;
        for(uint32_t i=0;i<64;++i)words[i]=0;
        sample=chunk<4 ? chunk : chunk>=8 && chunk<12 ? chunk-4 : chunk+1==chunks ? 8U : 9U;
        words[0]=0x47345350;words[1]=seq;words[2]=head;words[3]=chunk;
        words[4]=group;words[5]=lane;words[6]=chunk%4;words[7]=chunk&1U;words[9]=chunks;
    }
    __aicore__ inline void Set(uint32_t field,uint32_t value) {
        if(sample<9) {words[field]=value;touched|=1ULL<<field;}
    }
    __aicore__ inline void Done(uint32_t field) {
        if(!Active()) return;
        AscendC::SetFlag<AscendC::HardEvent::V_S>(vec);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(vec);Mark(field);
    }
    __aicore__ inline void Mark(uint32_t field) {Set(field,uint32_t(AscendC::GetSystemCycle()));}
    __aicore__ inline bool Active() {return sample<9;}
    __aicore__ inline __gm__ uint32_t* Cell(uint32_t field) {
        const uint64_t row=(((uint64_t(words[1])*heads+words[2])*blocks+words[4])*3+words[5])*9+sample;
        return reinterpret_cast<__gm__ uint32_t *>(tail+row*1024+(field/8)*128+(field%8)*4);
    }
    __aicore__ inline uint32_t Peer(uint32_t lane,uint32_t field) {
        if(!Active()) return 0;
        const uint64_t row=(((uint64_t(words[1])*heads+words[2])*blocks+words[4])*3+lane)*9+sample;
        return AscendC::ReadGmBypassDCache<uint32_t>(reinterpret_cast<__gm__ uint32_t *>(
            tail+row*1024+(field/8)*128+(field%8)*4));
    }
    __aicore__ inline void Store() {
        if(!Active()) return;
        const uint64_t row=(((uint64_t(words[1])*heads+words[2])*blocks+words[4])*3+words[5])*9+sample;
        for(uint32_t i=0;i<64;++i) if(touched&(1ULL<<i)) {
            auto ptr=reinterpret_cast<__gm__ uint32_t *>(tail+row*1024+(i/8)*128+(i%8)*4);
            AscendC::WriteGmBypassDCache<uint32_t>(ptr,words[i]);
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
};
}
#endif
