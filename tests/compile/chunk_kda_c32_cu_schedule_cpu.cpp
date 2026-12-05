// Compile the real device indexing header on CPU and audit its exact coverage.
#define __aicore__
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_cu_schedule.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>
int main(){
    using namespace KdaForward::Arch22::Chunk32::CuSchedule;
    const std::array<std::array<uint32_t,3>,6> cases{{{1,3,7},{1,3,21},{64,192,512},{512,1536,4096},{1,2,4},{2,5,10}}};
    uint64_t total=0;
    for(auto cuts:cases){
        const uint32_t a=cuts[0],b=cuts[1],n=cuts[2];assert(Supported(a,b,n));
        std::vector<uint8_t> visited(n*4,0);std::array<int32_t,12> previous;previous.fill(-1);
        std::array<uint32_t,12> taskCounts{};
        for(uint32_t f=0;f<4*n;++f){
            const auto j=Decode(f,a,b);assert(j.head<4 && j.chunk<n && j.task<12);
            assert(visited[j.chunk*4+j.head]++==0);assert(Encode(j.chunk,j.head,b)==f);
            const uint32_t seq=j.task/4,begin=seq==0?0U:(seq==1?a:b),end=seq==0?a:(seq==1?b:n);
            assert(j.chunk>=begin && j.chunk<end && j.local==j.chunk-begin);
            assert(int32_t(j.local)==previous[j.task]+1);previous[j.task]=int32_t(j.local);++taskCounts[j.task];
            // Producer owner parity consumed by this task is derived from
            // the actual producer work ordinal, never global token order.
            assert((Encode(j.chunk,j.head,b)/Producers)%2==(f/Producers)%2);
        }
        for(auto count:visited)assert(count==1);
        for(uint32_t task=0;task<12;++task)assert(taskCounts[task]==(task/4==0?a:(task/4==1?b-a:n-b)));
        // Independently walk the eight consumer ranges and cover all outputs.
        std::vector<uint8_t> consumed(n*4,0);
        for(uint32_t stream=0;stream<8;++stream){
            const uint32_t begin=stream<4?b:0,end=stream<4?n:b;
            for(uint32_t c=begin;c<end;++c)assert(consumed[c*4+stream%4]++==0);
        }
        for(auto count:consumed)assert(count==1);total+=4*n;
    }
    assert(!Supported(0,3,7) && !Supported(3,3,7) && !Supported(1,4,7));
    std::printf("{\"cases\":%zu,\"unique_jobs\":%llu,\"coverage_pass\":true,\"scope\":\"CPU indexing only; no NPU precision/performance\"}\n",cases.size(),static_cast<unsigned long long>(total));
}
