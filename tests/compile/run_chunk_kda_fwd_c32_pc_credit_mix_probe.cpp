// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Direct ACL check of the diagnostic eight-head producer/consumer ring.
#include <acl/acl.h>
#include <cstdint>
#include <cstdio>
#include <vector>

#ifndef KDA_PC_WORDS
#define KDA_PC_WORDS 4096
#endif
#ifndef KDA_PC_CHUNKS0
#define KDA_PC_CHUNKS0 512
#define KDA_PC_CHUNKS1 1024
#define KDA_PC_CHUNKS2 2560
#endif

#define CHECK(expr) do { auto e=(expr); if(e!=ACL_SUCCESS) { \
    std::fprintf(stderr,"%s failed: %d %s\n",#expr,e,aclGetRecentErrMsg()); \
    return 2; } } while(false)

int main(int argc,char **argv) {
    if(argc!=2)return 2;
    constexpr uint32_t heads=8, groups=2, lanes=2, slots=4, words=KDA_PC_WORDS;
    constexpr uint32_t aivCount=heads*groups*lanes;
    std::vector<int32_t> flags(2*slots*aivCount*8,-7);
    std::vector<int32_t> state(heads*slots*lanes*words,-17);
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
    CHECK(aclrtBinaryGetFunction(binary,"chunk_kda_fwd_c32_pc_credit_mix_probe",&function));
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
            if(answer[index*8]!=0 ||
               (group==1 && answer[index*8+1]!=20000+KDA_PC_CHUNKS2)) {
                std::fprintf(stderr,"head=%u group=%u lane=%u failures=%d observed=%d\n",
                    head,group,lane,answer[index*8],answer[index*8+1]);
                ++errors;
            }
        }
    for(uint32_t head=0;head<heads;++head)
      for(uint32_t slot=0;slot<slots;++slot)
        for(uint32_t lane=0;lane<lanes;++lane) {
            const uint32_t offset=(head*slots+slot)*lanes*words+lane*words;
            const int32_t expected=20000+KDA_PC_CHUNKS2-int32_t(slots)+1+int32_t(slot);
            if(state[offset]!=expected || state[offset+words-1]!=expected) {
                std::fprintf(stderr,"head=%u slot=%u lane=%u state=%d,%d expected=%d\n",
                    head,slot,lane,state[offset],state[offset+words-1],expected);
                ++errors;
            }
        }
    std::printf("pc_credit_seq_%d_%d_%d words=%u groups=%u lanes=%u errors=%u event_ms=%.6f\n",
                KDA_PC_CHUNKS0,KDA_PC_CHUNKS1,KDA_PC_CHUNKS2,
                words,heads*groups,lanes,errors,elapsedMs);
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
