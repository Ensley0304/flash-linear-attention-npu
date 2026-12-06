// Pure indexing for eight long streams and four two-head short streams.
#pragma once
#include <cstdint>
namespace KdaForward::Arch22::Chunk32::CuPairSchedule {
constexpr uint32_t Heads=8,Consumers=12,Producers=8,Tasks=24;
struct Job {uint32_t head,chunk,task,local;};
__aicore__ inline bool Supported(uint32_t a,uint32_t b,uint32_t n){return a>0 && a<b && b<n;}
__aicore__ inline Job Decode(uint32_t f,uint32_t a,uint32_t b,uint32_t n){
    const uint32_t longLength=n-b,shortLength=2*b,common=longLength<shortLength?longLength:shortLength;
    uint32_t head,chunk;
    if(f<12*common){
        const uint32_t stream=f%12,step=f/12;
        if(stream<8){head=stream;chunk=b+step;}
        else{head=2*(stream-8)+step/b;chunk=step%b;}
    }else{
        const uint32_t tail=f-12*common;
        if(longLength>shortLength){head=tail%8;chunk=b+common+tail/8;}
        else{const uint32_t step=common+tail/4;head=2*(tail%4)+step/b;chunk=step%b;}
    }
    const uint32_t seq=chunk>=b?2U:(chunk>=a?1U:0U);
    return Job{head,chunk,seq*8+head,chunk-(seq==2?b:(seq==1?a:0U))};
}
__aicore__ inline uint32_t Encode(uint32_t chunk,uint32_t head,uint32_t b,uint32_t n){
    const uint32_t longLength=n-b,shortLength=2*b,common=longLength<shortLength?longLength:shortLength;
    const bool isLong=chunk>=b;
    const uint32_t stream=isLong?head:8+head/2,step=isLong?chunk-b:chunk+(head%2)*b;
    if(step<common)return 12*step+stream;
    return 12*common+(isLong?8*(step-common)+head:4*(step-common)+head/2);
}
}
