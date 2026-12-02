// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Direct ACL check of the diagnostic 16-group MIX synchronization ring.
#include <acl/acl.h>
#include <cstdint>
#include <cstdio>
#include <vector>

#ifndef KDA_RING_CHUNKS
#define KDA_RING_CHUNKS 4096
#endif
#ifndef KDA_RING_WORDS
#define KDA_RING_WORDS 4096
#endif

#define CHECK(expr) do { auto e=(expr); if(e!=ACL_SUCCESS) { \
    std::fprintf(stderr,"%s failed: %d %s\n",#expr,e,aclGetRecentErrMsg()); \
    return 2; } } while(false)

int main(int argc,char **argv) {
    if(argc!=2)return 2;
    constexpr uint32_t heads=4, groups=4, lanes=2, words=KDA_RING_WORDS;
    constexpr uint32_t aivCount=heads*groups*lanes;
    std::vector<int32_t> flags(aivCount*8,-7);
    std::vector<int32_t> state(aivCount*words,-17);
    std::vector<int32_t> answer(aivCount*8,-1);
    std::fprintf(stderr,"START aclInit/SetDevice\n");
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    std::fprintf(stderr,"DONE SetDevice\n");
    aclrtStream stream=nullptr;
    CHECK(aclrtCreateStream(&stream));
    aclrtBinHandle binary=nullptr;
    CHECK(aclrtBinaryLoadFromFile(argv[1],nullptr,&binary));
    aclrtFuncHandle function=nullptr;
    CHECK(aclrtBinaryGetFunction(binary,"chunk_kda_fwd_c32_ib_ring_mix_probe",&function));
    void *dFlags=nullptr,*dState=nullptr,*dAnswer=nullptr;
    CHECK(aclrtMalloc(&dFlags,flags.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dState,state.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dAnswer,answer.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(dFlags,flags.size()*4,flags.data(),flags.size()*4,
                      ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dState,state.size()*4,state.data(),state.size()*4,
                      ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dAnswer,answer.size()*4,answer.data(),answer.size()*4,
                      ACL_MEMCPY_HOST_TO_DEVICE));
    void *args[]={dFlags,dState,dAnswer};
    aclrtEvent start=nullptr,stop=nullptr;
    CHECK(aclrtCreateEvent(&start));
    CHECK(aclrtCreateEvent(&stop));
    CHECK(aclrtRecordEvent(start,stream));
    std::fprintf(stderr,"START launch\n");
    CHECK(aclrtLaunchKernelWithHostArgs(function,heads*groups,stream,nullptr,
                                        args,sizeof(args),nullptr,0));
    CHECK(aclrtRecordEvent(stop,stream));
    std::fprintf(stderr,"DONE launch; START synchronize\n");
    CHECK(aclrtSynchronizeStream(stream));
    std::fprintf(stderr,"DONE synchronize\n");
    float elapsedMs=0;
    CHECK(aclrtEventElapsedTime(&elapsedMs,start,stop));
    CHECK(aclrtMemcpy(answer.data(),answer.size()*4,dAnswer,answer.size()*4,
                      ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK(aclrtMemcpy(state.data(),state.size()*4,dState,state.size()*4,
                      ACL_MEMCPY_DEVICE_TO_HOST));
    uint32_t errors=0;
    for(uint32_t head=0;head<heads;++head) for(uint32_t group=0;group<groups;++group)
        for(uint32_t lane=0;lane<lanes;++lane) {
            const uint32_t index=(head*groups+group)*lanes+lane;
            if(KDA_RING_CHUNKS>0 && group>=KDA_RING_CHUNKS)continue;
            const int32_t expected=KDA_RING_CHUNKS==0 ? 1000+index :
                (KDA_RING_CHUNKS<4 ? group+1 : KDA_RING_CHUNKS-3+group);
            if(answer[index*8]!=expected ||
               (KDA_RING_CHUNKS!=0 && (state[index*words]!=expected ||
               state[index*words+words-1]!=expected))) {
                std::fprintf(stderr,"head=%u group=%u lane=%u got=%d,%d,%d expected=%d\n",
                    head,group,lane,answer[index*8],state[index*words],
                    state[index*words+words-1],expected);
                ++errors;
            }
        }
    std::printf("ib_ring_%d_chunks words=%u groups=%u lanes=%u errors=%u event_ms=%.6f\n",
                KDA_RING_CHUNKS,words,heads*groups,lanes,errors,elapsedMs);
    CHECK(aclrtDestroyEvent(start));
    CHECK(aclrtDestroyEvent(stop));
    CHECK(aclrtFree(dFlags));
    CHECK(aclrtFree(dState));
    CHECK(aclrtFree(dAnswer));
    CHECK(aclrtBinaryUnLoad(binary));
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));
    CHECK(aclFinalize());
    return errors?1:0;
}
