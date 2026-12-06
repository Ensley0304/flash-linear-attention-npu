// Eight long and eight short streams, all real jobs from the first step.
#pragma once
#include <cstdint>
namespace FLC32V14_KdaForward::FLC32V14_Arch22::FLC32V14_Chunk32::FLC32V14_CuSplitSchedule {
constexpr uint32_t Heads=8,Consumers=16,Producers=4,Tasks=24;
__aicore__ inline int32_t SupplyWorker(uint32_t group,uint32_t lane){
    if(group<4)return int32_t(2*group+lane);
    const uint32_t consumer=group-4;
    if(lane==0)return int32_t(8+consumer);
    return consumer>=8?int32_t(24+consumer-8):-1;
}
__aicore__ inline int32_t CorrHead(uint32_t group,uint32_t lane){return group>=4 && group<12 && lane==1?int32_t(group-4):-1;}
struct Job {uint32_t head,chunk,task,local;};
__aicore__ inline bool Supported(uint32_t a,uint32_t b,uint32_t n){return a>0 && a<b && b<=n/2;}
__aicore__ inline Job Decode(uint32_t f,uint32_t a,uint32_t b){
    uint32_t head,chunk;
    if(f<16*b){const uint32_t stream=f%16,step=f/16;head=stream%8;chunk=stream<8?b+step:step;}
    else{const uint32_t tail=f-16*b;head=tail%8;chunk=2*b+tail/8;}
    const uint32_t seq=chunk>=b?2U:(chunk>=a?1U:0U);
    return Job{head,chunk,seq*8+head,chunk-(seq==2?b:(seq==1?a:0U))};
}
__aicore__ inline uint32_t Encode(uint32_t chunk,uint32_t head,uint32_t b){
    if(chunk<b)return 16*chunk+8+head;
    const uint32_t step=chunk-b;return step<b?16*step+head:16*b+8*(step-b)+head;
}
}
