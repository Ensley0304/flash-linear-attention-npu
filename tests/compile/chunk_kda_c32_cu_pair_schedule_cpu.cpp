// Audit actual shared device indexing, including unequal and equal stream tails.
#define __aicore__
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_cu_pair_schedule.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>
int main(){
    using namespace KdaForward::Arch22::Chunk32::CuPairSchedule;
    const std::array<std::array<uint32_t,3>,9> cases={{{7,1,3},{21,2,8},{512,64,192},{4096,512,1536},{4,1,2},{12,1,3},{6,1,2},{5,1,3},{3,1,2}}};
    uint64_t total=0;
    for(const auto& shape:cases){
        const auto n=shape[0],a=shape[1],b=shape[2];assert(Supported(a,b,n));
        std::vector<uint8_t> visited(8*n,0),consumed(8*n,0);std::array<int32_t,24> previous;previous.fill(-1);
        std::array<uint32_t,24> count{};
        for(uint32_t f=0;f<8*n;++f){
            const auto j=Decode(f,a,b,n);assert(j.head<8 && j.chunk<n && j.task<24);
            assert(visited[j.chunk*8+j.head]++==0);assert(Encode(j.chunk,j.head,b,n)==f);
            const uint32_t seq=j.task/8,begin=seq==0?0U:(seq==1?a:b),end=seq==0?a:(seq==1?b:n);
            assert(j.chunk>=begin && j.chunk<end && j.local==j.chunk-begin);
            assert(int32_t(j.local)==previous[j.task]+1);previous[j.task]=int32_t(j.local);++count[j.task];
            assert((Encode(j.chunk,j.head,b,n)/Producers)%2==(f/Producers)%2);
        }
        for(uint32_t task=0;task<24;++task)assert(count[task]==(task/8==0?a:(task/8==1?b-a:n-b)));
        for(uint32_t stream=0;stream<12;++stream){
            const uint32_t length=stream<8?n-b:2*b;
            for(uint32_t step=0;step<length;++step){
                const uint32_t h=stream<8?stream:2*(stream-8)+step/b,c=stream<8?b+step:step%b;
                assert(consumed[c*8+h]++==0);
            }
        }
        for(auto x:visited)assert(x==1);for(auto x:consumed)assert(x==1);total+=8*n;
    }
    assert(!Supported(0,2,3) && !Supported(2,2,4) && !Supported(1,3,3));
    std::printf("{\"cases\":%zu,\"unique_jobs\":%llu,\"coverage_pass\":true,\"scope\":\"CPU shared indexing only; no NPU precision/performance\"}\n",cases.size(),static_cast<unsigned long long>(total));
}
