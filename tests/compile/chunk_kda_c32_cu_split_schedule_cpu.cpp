// Compile the real device indexing header on CPU and audit its exact coverage.
#define __aicore__
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_cu_split_schedule.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>
int main(){
    using namespace KdaForward::Arch22::Chunk32::CuSplitSchedule;
    const std::array<std::array<uint32_t,3>,6> cases{{{1,3,7},{1,3,21},{64,192,512},{512,1536,4096},{1,2,4},{2,5,10}}};
    std::array<uint8_t,32> supply{};std::array<uint8_t,8> corr{};
    for(uint32_t g=0;g<20;++g)for(uint32_t lane=0;lane<2;++lane){
        const int32_t w=SupplyWorker(g,lane),h=CorrHead(g,lane);assert((w>=0)!=(h>=0));
        if(w>=0){assert(w<32);assert(supply[w]++==0);}else{assert(h<8);assert(corr[h]++==0);}
    }
    for(auto x:supply)assert(x==1);for(auto x:corr)assert(x==1);
    uint64_t total=0;
    for(auto cuts:cases){
        const uint32_t a=cuts[0],b=cuts[1],n=cuts[2];assert(Supported(a,b,n));
        std::vector<uint8_t> visited(n*8,0);std::array<int32_t,24> previous;previous.fill(-1);
        std::array<uint32_t,24> taskCounts{};
        for(uint32_t f=0;f<8*n;++f){
            const auto j=Decode(f,a,b);assert(j.head<8 && j.chunk<n && j.task<24);
            assert(visited[j.chunk*8+j.head]++==0);assert(Encode(j.chunk,j.head,b)==f);
            const uint32_t seq=j.task/8,begin=seq==0?0U:(seq==1?a:b),end=seq==0?a:(seq==1?b:n);
            assert(j.chunk>=begin && j.chunk<end && j.local==j.chunk-begin);
            assert(int32_t(j.local)==previous[j.task]+1);previous[j.task]=int32_t(j.local);++taskCounts[j.task];
            // Producer owner parity consumed by this task is derived from
            // the actual producer work ordinal, never global token order.
            assert((Encode(j.chunk,j.head,b)/Producers)%2==(f/Producers)%2);
        }
        for(auto count:visited)assert(count==1);
        for(uint32_t task=0;task<24;++task)assert(taskCounts[task]==(task/8==0?a:(task/8==1?b-a:n-b)));
        // Independently walk the sixteen consumer ranges and cover all outputs.
        std::vector<uint8_t> consumed(n*8,0);
        for(uint32_t stream=0;stream<16;++stream){
            const uint32_t begin=stream<8?b:0,end=stream<8?n:b;
            for(uint32_t c=begin;c<end;++c)assert(consumed[c*8+stream%8]++==0);
        }
        for(auto count:consumed)assert(count==1);total+=8*n;
    }
    assert(!Supported(0,3,7) && !Supported(3,3,7) && !Supported(1,4,7));
    std::printf("{\"cases\":%zu,\"unique_jobs\":%llu,\"coverage_pass\":true,\"scope\":\"CPU indexing only; no NPU precision/performance\"}\n",cases.size(),static_cast<unsigned long long>(total));
}
