// Pure indexing contract, shared by the device kernel and CPU coverage audit.
#pragma once
#include <cstdint>
namespace FLC32V04_KdaForward::FLC32V04_Arch22::FLC32V04_Chunk32::FLC32V04_CuSchedule {
constexpr uint32_t Heads=4,Consumers=8,Producers=12,Tasks=12;
struct Job {uint32_t head,chunk,task,local;};
__aicore__ inline bool Supported(uint32_t firstCut,uint32_t shortChunks,uint32_t chunks){
    return firstCut>0 && firstCut<shortChunks && shortChunks<=chunks/2;
}
// Four long streams (seq2) and four short streams (seq0 followed by seq1).
// Feed both from step0. Once short streams end, compact the long tail;
// no invalid padded jobs or unmatched hardware flag tokens are introduced.
__aicore__ inline Job Decode(uint32_t f,uint32_t firstCut,uint32_t shortChunks){
    uint32_t head,chunk;
    if(f<8*shortChunks){
        const uint32_t stream=f%8,step=f/8;head=stream%4;
        chunk=stream<4?shortChunks+step:step;
    }else{
        const uint32_t tail=f-8*shortChunks;head=tail%4;chunk=2*shortChunks+tail/4;
    }
    const uint32_t seq=chunk>=shortChunks?2U:(chunk>=firstCut?1U:0U);
    return Job{head,chunk,seq*4+head,chunk-(seq==2?shortChunks:(seq==1?firstCut:0U))};
}
__aicore__ inline uint32_t Encode(uint32_t chunk,uint32_t head,uint32_t shortChunks){
    if(chunk<shortChunks)return chunk*8+4+head;
    const uint32_t step=chunk-shortChunks;
    return step<shortChunks?step*8+head:8*shortChunks+(step-shortChunks)*4+head;
}
}
