#include <cassert>
#include <cstdint>
#include <iostream>
#include <set>
#define __aicore__
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_native_h4_cube_schedule.h"
int main(){
    using namespace KdaForward::Arch22::Chunk32::NativeH4CubeSchedule;
    uint64_t jobs=0;
    for(uint32_t chunks:{1U,21U,512U,4096U})for(uint32_t bands:{2U,4U}){
        std::set<uint32_t> av,score;const uint32_t producers=20-Heads*bands;
        for(uint32_t worker=0;worker<Supply;++worker)for(uint32_t f=worker;f<Heads*chunks;f+=Supply){
            auto j=Decode(f);assert(j.head==worker%Heads && j.chunk<chunks && j.task==j.head && j.local==j.chunk);
            assert(av.insert(j.chunk*Heads+j.head).second);++jobs;
        }
        for(uint32_t g=0;g<producers;++g)for(uint32_t f=g;f<Heads*chunks;f+=producers){auto j=Decode(f);assert(score.insert(j.chunk*Heads+j.head).second);}
        assert(av==score && av.size()==Heads*chunks);
        uint32_t columns[Heads][128]{};
        for(uint32_t consumer=0;consumer<Heads*bands;++consumer){
            const uint32_t h=Head(consumer,bands),b=Band(consumer,bands);assert(h*bands+b==consumer);
            for(uint32_t v=b*(128/bands);v<(b+1)*(128/bands);++v)++columns[h][v];
        }
        for(auto &head:columns)for(auto count:head)assert(count==1);
    }
    std::cout<<"PASS CPU-only shared H4 CubeCorr job/value coverage, jobs="<<jobs<<"; no NPU precision/speed claim\n";
}
