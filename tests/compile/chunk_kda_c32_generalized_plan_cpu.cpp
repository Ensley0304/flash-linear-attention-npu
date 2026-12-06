#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_host/native/chunk_kda_c32_plan.h"
#define __aicore__
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_cu_schedule.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_cu_split_schedule.h"
#undef __aicore__
#include <cassert>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    using namespace KdaC32Native;
    namespace schedule4=KdaForward::Arch22::Chunk32::CuSchedule;
    namespace schedule8=KdaForward::Arch22::Chunk32::CuSplitSchedule;
    static_assert(MaxTokens*8*128*4<std::numeric_limits<int32_t>::max());
    static_assert(MaxTokens/32*8+40<std::numeric_limits<uint32_t>::max());
    uint64_t checked=0,jobs=0;
    const uint64_t lengths[]={32,64,96,224,256,288,672,4096,8192,12288,16384,16416,
                              24576,32768,65536,98304,131040,131072};
    for(uint64_t tokens:lengths) for(uint64_t heads:{4,8}) {
        int64_t dense[]={0,static_cast<int64_t>(tokens)};
        int64_t cuts[]={0,32,64,static_cast<int64_t>(tokens)};
        const auto expectedDense=heads==8?Variant::H8Dense:
            tokens<=ShortMaxTokens?Variant::H4DenseShort:Variant::H4DenseLong;
        assert(Select(tokens,heads,nullptr,0)==expectedDense);++checked;
        assert(Select(tokens,heads,dense,2)==expectedDense);++checked;
        for(size_t size:{0,2,4}) {
            const auto *cu=size==0?nullptr:size==2?dense:cuts;
            const bool supported=size!=4 || tokens>=128;
            const auto selected=Select(tokens,heads,cu,size);
            assert((selected!=Variant::None)==supported);++checked;
            for(uint32_t id=0;id<=7;++id) {
                Config config{};const auto variant=static_cast<Variant>(id);
                assert(MakeConfig(variant,tokens,heads,cu,size,config)==(supported && variant==selected));++checked;
                if(supported && variant==selected) {
                    assert(config.heads==heads && config.chunks==tokens/32 && !config.dual && !config.hasInitial && !config.exportState);
                    assert(config.sequences==(size==4?3U:1U));assert(WorkspaceBytes(variant)>0);
                    for(size_t i=0;i<(size==4?4U:2U);++i)assert(config.cu[i]==(size==4?cuts[i]:dense[i]));
                }
            }
        }
        int64_t ratio[]={0,static_cast<int64_t>(tokens/8),static_cast<int64_t>(3*tokens/8),static_cast<int64_t>(tokens)};
        assert((Select(tokens,heads,ratio,4)!=Variant::None)==(tokens%256==0));++checked;
        int64_t bad[]={0,1,64,static_cast<int64_t>(tokens)};
        assert(Select(tokens,heads,bad,4)==Variant::None);++checked;
        bad[1]=0;assert(Select(tokens,heads,bad,4)==Variant::None);++checked;
        assert(Select(tokens,heads,nullptr,4)==Variant::None);++checked;
        assert(Select(tokens,heads,cuts,3)==Variant::None);++checked;
    }
    // Cross-check the host capability with the actual device schedulers and
    // prove their producer/owner mapping is a bijection for short streams.
    for(uint32_t n=4;n<=64;++n) for(uint32_t b=2;b<=n/2+1;++b)
        for(uint32_t a=1;a<b;++a) for(uint32_t h:{4,8}) {
            const bool supported=h==4?schedule4::Supported(a,b,n):schedule8::Supported(a,b,n);
            int64_t cu[]={0,int64_t(a)*32,int64_t(b)*32,int64_t(n)*32};
            assert((Select(uint64_t(n)*32,h,cu,4)!=Variant::None)==supported);++checked;
            if(!supported)continue;
            std::vector<uint32_t> counts(n*h);
            for(uint32_t f=0;f<n*h;++f) {
                uint32_t head,chunk,task,local,encoded;
                if(h==4) {auto j=schedule4::Decode(f,a,b);head=j.head;chunk=j.chunk;task=j.task;local=j.local;encoded=schedule4::Encode(chunk,head,b);}
                else {auto j=schedule8::Decode(f,a,b);head=j.head;chunk=j.chunk;task=j.task;local=j.local;encoded=schedule8::Encode(chunk,head,b);}
                assert(head<h && chunk<n && encoded==f);++counts[chunk*h+head];
                uint32_t seq=chunk>=b?2:chunk>=a?1:0;
                assert(task==seq*h+head && local==chunk-(seq==2?b:seq==1?a:0));++jobs;
            }
            for(auto value:counts)assert(value==1);
        }
    const uint64_t invalidLengths[]={0,1,31,33,8191,8193,16383,16385,131073,131104,
                                    0x7fffffffULL,0x80000000ULL,0x7fffffffffffffffULL,0xffffffffffffffffULL};
    for(uint64_t tokens:invalidLengths) {assert(Select(tokens,4,nullptr,0)==Variant::None);++checked;}
    for(uint64_t heads:{0,1,2,3,5,7,9,16}) {assert(Select(8192,heads,nullptr,0)==Variant::None);++checked;}
    int64_t invalid[]={0,std::numeric_limits<int64_t>::min(),64,8192};
    assert(Select(8192,4,invalid,4)==Variant::None);++checked;
    invalid[1]=32;invalid[2]=std::numeric_limits<int64_t>::max();
    assert(Select(8192,8,invalid,4)==Variant::None);++checked;
    std::cout<<"PASS generalized native plan "<<checked<<" route/config checks, "<<jobs<<" exact scheduler jobs\n";
}
