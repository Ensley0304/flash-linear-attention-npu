#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_host/native/chunk_kda_c32_plan.h"
#define __aicore__
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_cu_schedule.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_cu_split_schedule.h"
#undef __aicore__
#include <cassert>
#include <iostream>
#include <limits>
#include <vector>
using namespace KdaC32Native;
namespace schedule4=KdaForward::Arch22::Chunk32::CuSchedule;
namespace schedule8=KdaForward::Arch22::Chunk32::CuSplitSchedule;
uint64_t checks=0,jobs=0;
void configCheck(uint64_t t,uint64_t h,const int64_t* cu,size_t size,bool supported) {
    const auto chosen=Select(t,h,cu,size);assert((chosen!=Variant::None)==supported);++checks;
    for(uint32_t id=0;id<=14;++id) {
        Config c{};const auto variant=static_cast<Variant>(id);
        assert(MakeConfig(variant,t,h,cu,size,c)==(supported && variant==chosen));++checks;
        if(supported && variant==chosen) {
            uint64_t n=KdaC32Tail::Ceil32(t);
            if(size==4)n=KdaC32Tail::Ceil32(cu[1])+KdaC32Tail::Ceil32(cu[2]-cu[1])+KdaC32Tail::Ceil32(t-cu[2]);
            assert(c.heads==h && c.chunks==n && c.sequences==(size==4?3U:1U));
            assert(!c.dual && !c.hasInitial && !c.exportState && WorkspaceBytes(variant)>0);
            for(size_t i=0;i<(size==4?4U:2U);++i)assert(c.cu[i]==(size==4?cu[i]:i==0?0:int64_t(t)));
        }
    }
}
void scheduleCheck(uint32_t len0,uint32_t len1,uint32_t len2,uint32_t h) {
    const uint32_t a=KdaC32Tail::Ceil32(len0),b=a+KdaC32Tail::Ceil32(len1),n=b+KdaC32Tail::Ceil32(len2);
    const uint32_t t=len0+len1+len2;int64_t cu[]={0,int64_t(len0),int64_t(len0+len1),int64_t(t)};
    const bool supported=h==4?schedule4::Supported(a,b,n):schedule8::Supported(a,b,n);
    configCheck(t,h,cu,4,supported);
    if(!supported)return;
    std::vector<uint8_t> counts(n*h);
    for(uint32_t f=0;f<n*h;++f) {
        uint32_t head,chunk,task,local,encoded;
        if(h==4){auto j=schedule4::Decode(f,a,b);head=j.head;chunk=j.chunk;task=j.task;local=j.local;encoded=schedule4::Encode(chunk,head,b);}
        else {auto j=schedule8::Decode(f,a,b);head=j.head;chunk=j.chunk;task=j.task;local=j.local;encoded=schedule8::Encode(chunk,head,b);}
        const uint32_t seq=chunk>=b?2:chunk>=a?1:0;
        assert(head<h && chunk<n && encoded==f && task==seq*h+head && local==chunk-(seq==2?b:seq==1?a:0));
        const uint32_t realStart=uint32_t(cu[seq])+local*32,realEnd=uint32_t(cu[seq+1]);
        assert(realStart<realEnd);const uint32_t valid=realEnd-realStart<32?realEnd-realStart:32;
        assert(valid>=1 && valid<=32 && realStart+valid<=t);
        ++counts[chunk*h+head];++jobs;
    }
    for(auto value:counts)assert(value==1);
}
template<class L>void layoutCheck() {
    assert(L::Meta%512==0 && L::Bytes%512==0 && L::MetaBytes>=4*sizeof(uint64_t));
    for(uint64_t s=0;s<L::S;++s) {
        assert(L::Sequence(s)%512==0 && L::Sequence(s)+L::SequenceBytes<=L::Bytes);
        for(uint64_t offset:{L::Q,L::K,L::V,L::G,L::Beta,L::Output})assert(offset%512==0);
        assert(L::K-L::Q==8192*L::H && L::V-L::K==8192*L::H && L::G-L::V==8192*L::H);
        assert(L::Beta-L::G==16384*L::H && L::Output-L::Beta==128*L::H && L::SequenceBytes-L::Output==8192*L::H);
    }
    ++checks;
}
int main() {
    static_assert((MaxTokens/32+2)*32*8*128*4<std::numeric_limits<int32_t>::max());
    static_assert((MaxTokens/32+2)*8+40<std::numeric_limits<uint32_t>::max());
    for(uint64_t t=1;t<=MaxTokens;++t)for(uint64_t h:{4,8}) {
        const auto selected=Select(t,h,nullptr,0);assert(selected!=Variant::None);
        const bool tail=t%32!=0;assert((uint32_t(selected)>=8)==tail);++checks;
        const uint64_t n=KdaC32Tail::Ceil32(t),last=(n-1)*32,valid=t-last;
        assert(n>=1 && n<=4096 && valid>=1 && valid<=32 && last+valid==t);
    }
    const uint64_t lengths[]={1,15,16,17,31,32,33,63,64,65,95,96,97,127,128,129,224,256,288,672,4096,8191,8192,8193,12288,16383,16384,16385,16416,24576,32768,65536,98304,131040,131071,131072};
    for(uint64_t t:lengths)for(uint64_t h:{4,8}) {
        int64_t dense[]={0,int64_t(t)};configCheck(t,h,nullptr,0,true);configCheck(t,h,dense,2,true);
        int64_t cu[]={0,int64_t(t/8),int64_t(3*t/8),int64_t(t)};
        bool supported=cu[1]>0 && cu[1]<cu[2] && cu[2]<int64_t(t) && KdaC32Tail::Ceil32(cu[1])+KdaC32Tail::Ceil32(cu[2]-cu[1])<=KdaC32Tail::Ceil32(t-cu[2]);
        configCheck(t,h,cu,4,supported);
    }
    // Aligned historical scheduler contracts and exhaustive short mappings.
    for(uint32_t n=4;n<=64;++n)for(uint32_t b=2;b<=n/2+1;++b)for(uint32_t a=1;a<b;++a)for(uint32_t h:{4,8})scheduleCheck(32*a,32*(b-a),32*(n-b),h);
    const uint32_t spans[]={1,15,16,17,31,32,33,63,64,65,95,96,127,128,129,223,256,257};
    for(auto a:spans)for(auto b:spans)for(auto c:spans)for(uint32_t h:{4,8})scheduleCheck(a,b,c,h);
    layoutCheck<KdaC32Tail::Layout<4,1,7502336>>();layoutCheck<KdaC32Tail::Layout<4,3,10453760>>();
    layoutCheck<KdaC32Tail::Layout<8,1,14969856>>();layoutCheck<KdaC32Tail::Layout<8,3,20880896>>();
    for(uint64_t t:{0ULL,131073ULL,131104ULL,0x7fffffffULL,0x80000000ULL,0x7fffffffffffffffULL,0xffffffffffffffffULL}){assert(Select(t,4,nullptr,0)==Variant::None);++checks;}
    for(uint64_t h:{0,1,2,3,5,7,9,16}){assert(Select(8192,h,nullptr,0)==Variant::None);++checks;}
    int64_t bad[]={0,64,32,8192};assert(Select(8192,4,bad,4)==Variant::None);bad[1]=0;bad[2]=64;assert(Select(8192,8,bad,4)==Variant::None);
    assert(Select(8192,4,nullptr,4)==Variant::None && Select(8192,4,bad,3)==Variant::None);checks+=4;
    std::cout<<"PASS native whole/tail plan "<<checks<<" route/config/layout checks, "<<jobs<<" real/virtual scheduler jobs\n";
}
