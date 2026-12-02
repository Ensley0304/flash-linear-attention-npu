// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Direct ACL check of S6 Kres^T @ Y, including the full 64 KiB Delta output.
#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int C=32,K=128,V=128;
float FromBf16(uint16_t b) { uint32_t u=uint32_t(b)<<16;float f;
    std::memcpy(&f,&u,4);return f; }
uint16_t ToBf16(float f) { uint32_t u;std::memcpy(&u,&f,4);
    return uint16_t((u+0x7fffU+((u>>16)&1U))>>16); }
#define CHECK(expr) do { auto e=(expr); if(e!=ACL_SUCCESS) { \
    std::fprintf(stderr,"%s failed: %d %s\n",#expr,e,aclGetRecentErrMsg()); \
    return 2; } } while(false)
}

int main(int argc,char **argv) {
    if(argc<2 || argc>3) return 2;
    const bool basis=argc==3 && std::strcmp(argv[2],"basis")==0;
    std::vector<uint16_t> kres(C*K),y(C*V);
    std::vector<float> delta(K*V,-999.0F),ref(K*V);
    for(size_t i=0;i<kres.size();++i)
        kres[i]=ToBf16(0.025F*std::sin(float(i)*0.031F));
    for(size_t i=0;i<y.size();++i)
        y[i]=ToBf16(0.02F*std::cos(float(i)*0.017F));
    if(basis) {
        std::fill(kres.begin(),kres.end(),uint16_t(0));
        std::fill(y.begin(),y.end(),uint16_t(0));
        for(int row=0;row<C;++row) {
            kres[row*K]=ToBf16(1.0F);
            y[row*V]=ToBf16(1.0F);
        }
    }
    for(int k=0;k<K;++k) for(int v=0;v<V;++v) {
        double sum=0;
        for(int i=0;i<C;++i)
            sum+=double(FromBf16(kres[i*K+k]))*FromBf16(y[i*V+v]);
        ref[k*V+v]=float(sum);
    }
    CHECK(aclInit(nullptr));CHECK(aclrtSetDevice(0));
    aclrtStream stream=nullptr;CHECK(aclrtCreateStream(&stream));
    aclrtBinHandle binary=nullptr;CHECK(aclrtBinaryLoadFromFile(argv[1],nullptr,&binary));
    aclrtFuncHandle function=nullptr;
    CHECK(aclrtBinaryGetFunction(binary,"chunk_kda_fwd_c32_delta_probe",&function));
    void *dk=nullptr,*dy=nullptr,*dd=nullptr;
    CHECK(aclrtMalloc(&dk,kres.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dy,y.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dd,delta.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(dk,kres.size()*2,kres.data(),kres.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dy,y.size()*2,y.data(),y.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dd,delta.size()*4,delta.data(),delta.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
    void *args[]={dk,dy,dd};
    CHECK(aclrtLaunchKernelWithHostArgs(function,1,stream,nullptr,args,sizeof(args),nullptr,0));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(delta.data(),delta.size()*4,dd,delta.size()*4,ACL_MEMCPY_DEVICE_TO_HOST));
    float maxAbs=0;int bad=0;
    for(size_t i=0;i<delta.size();++i) {
        if(!std::isfinite(delta[i]) || delta[i]==-999.0F) {++bad;continue;}
        maxAbs=std::max(maxAbs,std::abs(delta[i]-ref[i]));
    }
    for(int kb=0;kb<8;++kb) {
        std::printf("tile row %d:",kb);
        for(int vb=0;vb<8;++vb) {
            float tileMax=0;
            for(int kr=0;kr<16;++kr)for(int vr=0;vr<16;++vr) {
                int i=(kb*16+kr)*V+vb*16+vr;
                tileMax=std::max(tileMax,std::abs(delta[i]-ref[i]));
            }
            std::printf(" %.3g",tileMax);
        }
        std::printf("\n");
    }
    std::printf("delta32 max_abs=%g bad=%d sample=%g/%g\n",
                maxAbs,bad,delta[0],ref[0]);
    if(basis) {
        int shown=0;
        for(int k=0;k<K;++k)for(int v=0;v<V;++v)
            if(std::abs(delta[k*V+v])>1e-4F && shown++<24)
                std::printf("nonzero (%d,%d)=%g\n",k,v,delta[k*V+v]);
        std::printf("nonzero count=%d\n",shown);
    }
    CHECK(aclrtFree(dk));CHECK(aclrtFree(dy));CHECK(aclrtFree(dd));
    CHECK(aclrtBinaryUnLoad(binary));CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));CHECK(aclFinalize());
    return bad==0 && maxAbs<1e-5F ? 0 : 1;
}
