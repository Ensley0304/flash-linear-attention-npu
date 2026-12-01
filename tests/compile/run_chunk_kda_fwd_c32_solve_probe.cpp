// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Direct ACL check for the S2 single-owner inverse and score masking.
#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int C = 32;
float FromBf16(uint16_t b) {
    uint32_t u=uint32_t(b)<<16;
    float f; std::memcpy(&f,&u,4); return f;
}
#define CHECK(expr) do { auto e=(expr); if(e!=ACL_SUCCESS) { \
    std::fprintf(stderr,"%s failed: %d %s\n",#expr,e,aclGetRecentErrMsg()); \
    return 2; } } while(false)
}

int main(int argc, char **argv) {
    if (argc!=2) return 2;
    std::vector<float> score(2*C*C,NAN),beta(C);
    for(int i=0;i<C;++i) {
        beta[i]=0.2F+0.6F*float(i)/float(C-1);
        for(int j=0;j<=i;++j) {
            score[i*C+j]=0.02F*std::sin(i*17.0F+j*0.23F);
            score[C*C+i*C+j]=0.1F*std::cos(i*0.37F+j*0.13F);
        }
    }
    std::vector<float> inverse(C*C,0.0F);
    for(int i=0;i<C;++i) {
        inverse[i*C+i]=1.0F;
        for(int k=0;k<i;++k) {
            float coefficient=-beta[i]*score[i*C+k];
            for(int j=0;j<C;++j)
                inverse[i*C+j]+=coefficient*inverse[k*C+j];
        }
    }
    std::vector<uint16_t> output(2*C*C);
    CHECK(aclInit(nullptr)); CHECK(aclrtSetDevice(0));
    aclrtStream stream=nullptr; CHECK(aclrtCreateStream(&stream));
    aclrtBinHandle binary=nullptr; CHECK(aclrtBinaryLoadFromFile(argv[1],nullptr,&binary));
    aclrtFuncHandle function=nullptr;
    CHECK(aclrtBinaryGetFunction(binary,"chunk_kda_fwd_c32_solve_compile_probe",&function));
    void *ds=nullptr,*db=nullptr,*do_=nullptr;
    CHECK(aclrtMalloc(&ds,score.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&db,beta.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&do_,output.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(ds,score.size()*4,score.data(),score.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(db,beta.size()*4,beta.data(),beta.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
    void *args[]={ds,db,do_};
    CHECK(aclrtLaunchKernelWithHostArgs(function,1,stream,nullptr,args,sizeof(args),nullptr,0));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(output.data(),output.size()*2,do_,output.size()*2,ACL_MEMCPY_DEVICE_TO_HOST));
    float maxM=0,maxA=0;
    int bad=0;
    for(int i=0;i<C;++i) for(int j=0;j<C;++j) {
        int x=i*C+j;
        float m=FromBf16(output[x]),a=FromBf16(output[C*C+x]);
        float wantA=j<=i?score[C*C+x]:0.0F;
        if(!std::isfinite(m)||!std::isfinite(a)) { ++bad; continue; }
        maxM=std::max(maxM,std::abs(m-inverse[x]));
        maxA=std::max(maxA,std::abs(a-wantA));
    }
    std::printf("solve32 max_m_abs=%g max_a_abs=%g bad=%d diag=%g,%g\n",
                maxM,maxA,bad,FromBf16(output[0]),
                FromBf16(output[(C-1)*C+C-1]));
    CHECK(aclrtFree(ds)); CHECK(aclrtFree(db)); CHECK(aclrtFree(do_));
    CHECK(aclrtBinaryUnLoad(binary)); CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0)); CHECK(aclFinalize());
    return bad==0 && maxM<0.01F && maxA<0.001F ? 0 : 1;
}
