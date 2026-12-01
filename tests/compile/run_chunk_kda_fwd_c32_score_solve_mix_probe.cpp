// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// One ACL launch checks S1 Cube -> S2 single-owner Vector synchronization.
#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int C=32,K=128;
float FromBf16(uint16_t b) { uint32_t u=uint32_t(b)<<16; float f;
    std::memcpy(&f,&u,4); return f; }
uint16_t ToBf16(float f) { uint32_t u; std::memcpy(&u,&f,4);
    return uint16_t((u+0x7fffU+((u>>16)&1U))>>16); }
#define CHECK(expr) do { auto e=(expr); if(e!=ACL_SUCCESS) { \
    std::fprintf(stderr,"%s failed: %d %s\n",#expr,e,aclGetRecentErrMsg()); \
    return 2; } } while(false)
}

int main(int argc,char **argv) {
    if(argc!=2 && argc!=3) return 2;
    const bool strong=argc==3;
    constexpr float scale=0.08838834764831845F;
    std::vector<uint16_t> q(C*K),kp(C*K),km(C*K);
    std::vector<float> beta(C),score(2*C*C,NAN);
    std::vector<uint16_t> output(2*C*C);
    for(int i=0;i<C;++i) {
        beta[i]=0.2F+0.6F*float(i)/float(C-1);
        for(int k=0;k<K;++k) {
            int x=i*K+k;
            float g=(strong?-5.0F:-0.05F)*(i+1);
            float a=strong?-80.0F:-0.8F;
            q[x]=ToBf16(scale*0.02F*std::sin(x*0.013F)*std::exp(g-a));
            kp[x]=ToBf16(0.02F*std::cos(x*0.017F)*std::exp(g-a));
            km[x]=ToBf16(0.02F*std::cos(x*0.017F)*std::exp(a-g));
        }
    }
    std::vector<float> B(C*C,0),A(C*C,0),M(C*C,0);
    for(int i=0;i<C;++i) for(int j=0;j<=i;++j) {
        double b=0,a=0;
        for(int k=0;k<K;++k) {
            float right=FromBf16(km[j*K+k]);
            b+=double(FromBf16(kp[i*K+k]))*right;
            a+=double(FromBf16(q[i*K+k]))*right;
        }
        B[i*C+j]=float(b); A[i*C+j]=float(a);
    }
    for(int i=0;i<C;++i) {
        M[i*C+i]=1;
        for(int k=0;k<i;++k) for(int j=0;j<C;++j)
            M[i*C+j]-=beta[i]*B[i*C+k]*M[k*C+j];
    }
    CHECK(aclInit(nullptr)); CHECK(aclrtSetDevice(0));
    aclrtStream stream=nullptr; CHECK(aclrtCreateStream(&stream));
    aclrtBinHandle binary=nullptr; CHECK(aclrtBinaryLoadFromFile(argv[1],nullptr,&binary));
    aclrtFuncHandle function=nullptr;
    CHECK(aclrtBinaryGetFunction(binary,"chunk_kda_fwd_c32_score_solve_mix_probe",&function));
    void *dq=nullptr,*dkp=nullptr,*dkm=nullptr,*db=nullptr,*ds=nullptr,*do_=nullptr;
    CHECK(aclrtMalloc(&dq,q.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dkp,kp.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dkm,km.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&db,beta.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&ds,score.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&do_,output.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(dq,q.size()*2,q.data(),q.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dkp,kp.size()*2,kp.data(),kp.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dkm,km.size()*2,km.data(),km.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(db,beta.size()*4,beta.data(),beta.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(ds,score.size()*4,score.data(),score.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
    void *args[]={dq,dkp,dkm,db,ds,do_};
    CHECK(aclrtLaunchKernelWithHostArgs(function,1,stream,nullptr,args,sizeof(args),nullptr,0));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(output.data(),output.size()*2,do_,output.size()*2,ACL_MEMCPY_DEVICE_TO_HOST));
    float maxM=0,maxA=0;int bad=0;
    for(int x=0;x<C*C;++x) {
        float m=FromBf16(output[x]),a=FromBf16(output[C*C+x]);
        if(!std::isfinite(m)||!std::isfinite(a)) { ++bad; continue; }
        maxM=std::max(maxM,std::abs(m-M[x]));
        maxA=std::max(maxA,std::abs(a-A[x]));
    }
    std::printf("mix_score_solve strong=%d max_m_abs=%g max_a_abs=%g bad=%d\n",
                strong,maxM,maxA,bad);
    CHECK(aclrtFree(dq)); CHECK(aclrtFree(dkp)); CHECK(aclrtFree(dkm));
    CHECK(aclrtFree(db)); CHECK(aclrtFree(ds)); CHECK(aclrtFree(do_));
    CHECK(aclrtBinaryUnLoad(binary)); CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0)); CHECK(aclFinalize());
    return bad==0 && maxM<0.01F && maxA<0.002F ? 0 : 1;
}
