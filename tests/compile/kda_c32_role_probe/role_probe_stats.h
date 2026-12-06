// Private measurement only. Never included by the frozen production objects.
#pragma once
#include "kernel_operator.h"
#include <cstdint>
namespace KdaC32RoleProbe {
constexpr uint32_t Words=96,Stride=512,Actors=60;
enum WaitKind : uint32_t {FactorInput=0,ScoreReady=1,ConsumerFactor=2,GammaReady=3,SolveReady=4,RecordFree=5};
template<bool Enabled> struct Stats {
    uint64_t words[Words];
    __aicore__ inline Stats() {for(uint32_t i=0;i<Words;++i)words[i]=0;}
    __aicore__ inline void Begin(uint32_t chunks) {
        words[0]=0x4b4441333250524fULL;words[1]=1;
        words[3]=AscendC::GetBlockIdx();
#if defined(__DAV_C220_CUBE__)
        words[2]=0;words[4]=words[3];words[5]=0;words[7]=words[4]<4?1:2;
#else
        words[2]=1;words[4]=words[3]/2;words[5]=AscendC::GetSubBlockIdx();words[7]=3;
#endif
        // Raw hardware register retained; no assumption that block_idx is physical.
        words[6]=get_coreid();words[9]=AscendC::GetSystemCycle();words[14]=chunks;words[15]=Enabled;words[86]=64;
    }
    template<uint32_t Kind>
    __aicore__ inline void Wait(__gm__ int32_t* pointer,uint32_t expected,
        uint32_t task,uint32_t chunk,uint32_t slot,uint32_t generation) {
        if constexpr(Enabled)++words[88+Kind];
        // Deterministic sparse diagnostics: first two chunks and each 64th.
        // The reported maximum is only the maximum of the sampled waits.
        if(!Enabled || !(chunk<2 || chunk%64==0)) {
            while(AscendC::ReadGmBypassDCache<int32_t>(pointer)<int32_t(expected)) {
                const uint64_t retry=AscendC::GetSystemCycle()+4;
                while(AscendC::GetSystemCycle()<retry) {}
            }
        } else {
            const uint64_t begin=AscendC::GetSystemCycle();uint64_t polls=0;
            // Exact original poll/throttle order. No GM writes in the poll.
            while(AscendC::ReadGmBypassDCache<int32_t>(pointer)<int32_t(expected)) {
                ++polls;const uint64_t retry=AscendC::GetSystemCycle()+4;
                while(AscendC::GetSystemCycle()<retry) {}
            }
            const uint64_t ticks=AscendC::GetSystemCycle()-begin;
            constexpr uint32_t at=16+Kind*6,event=56+Kind*4;
            ++words[at];words[at+1]+=polls==0;words[at+2]+=polls!=0;
            words[at+3]+=polls;words[at+4]+=ticks;
            if(ticks>words[at+5] || words[at]==1) {
                words[at+5]=ticks;words[event]=task;words[event+1]=chunk;
                words[event+2]=slot;words[event+3]=generation;
            }
        }
    }
    __aicore__ inline void Future(bool hit,uint64_t ticks) {
        if constexpr(Enabled) {
            ++words[80];words[81]+=hit;words[82]+=!hit;words[84]+=ticks;
            if(ticks>words[85])words[85]=ticks;
        }
    }
    __aicore__ inline void Dump(GM_ADDR destination) {
        words[12]=AscendC::GetSystemCycle();AscendC::PipeBarrier<PIPE_ALL>();
        words[13]=AscendC::GetSystemCycle();
        const uint32_t row=words[2]==0 ? uint32_t(words[3]):20+uint32_t(words[3]);
        auto* target=reinterpret_cast<__gm__ uint64_t*>(destination)+uint64_t(row)*Stride;
        // DAV2201 st_dev only writes offsets [0,32) of each 128B line.
        // Pack four uint64 values per line; all holes remain caller canaries.
        for(uint32_t i=0;i<Words;++i)AscendC::WriteGmBypassDCache<uint64_t>(target+(i/4)*16+i%4,words[i]);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
};
} // namespace KdaC32RoleProbe
