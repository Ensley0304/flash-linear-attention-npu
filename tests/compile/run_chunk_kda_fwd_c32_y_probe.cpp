// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Direct ACL check that S5 writes Y into L1 for a later Cube consumer.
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
    std::vector<uint16_t> qZero(C*K,0),stateZero(K*V,0),m(C*C),c(C*V),a(C*C,0),out(C*V);
    for(int i=0;i<C;++i) {
        a[i*C+i]=ToBf16(1.0F);
        for(int j=0;j<C;++j)
            m[i*C+j]=ToBf16(i==j?1.0F:(i>j?0.005F*std::sin(i*0.11F+j*0.19F):0.0F));
    }
    for(size_t x=0;x<c.size();++x)
        c[x]=ToBf16(0.02F*std::sin(float(x)*0.021F));
    if(basis) {
        std::fill(c.begin(),c.end(),uint16_t(0));
        c[0]=ToBf16(1.0F);
    }
    std::vector<float> ref(C*V);
    for(int i=0;i<C;++i) for(int v=0;v<V;++v) {
        double sum=0;
        for(int j=0;j<C;++j)
            sum+=double(FromBf16(m[i*C+j]))*FromBf16(c[j*V+v]);
        ref[i*V+v]=float(sum);
    }
    CHECK(aclInit(nullptr));CHECK(aclrtSetDevice(0));
    aclrtStream stream=nullptr;CHECK(aclrtCreateStream(&stream));
    aclrtBinHandle binary=nullptr;CHECK(aclrtBinaryLoadFromFile(argv[1],nullptr,&binary));
    aclrtFuncHandle function=nullptr;
    CHECK(aclrtBinaryGetFunction(binary,"chunk_kda_fwd_c32_y_probe",&function));
    void *dq=nullptr,*dh=nullptr,*dm=nullptr,*dc=nullptr,*da=nullptr,*do_=nullptr;
    CHECK(aclrtMalloc(&dq,qZero.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dh,stateZero.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dm,m.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dc,c.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&da,a.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&do_,out.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(dq,qZero.size()*2,qZero.data(),qZero.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dh,stateZero.size()*2,stateZero.data(),stateZero.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dm,m.size()*2,m.data(),m.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dc,c.size()*2,c.data(),c.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(da,a.size()*2,a.data(),a.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    void *args[]={dq,dh,dm,dc,da,do_};
    CHECK(aclrtLaunchKernelWithHostArgs(function,1,stream,nullptr,args,sizeof(args),nullptr,0));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(out.data(),out.size()*2,do_,out.size()*2,ACL_MEMCPY_DEVICE_TO_HOST));
    float maxAbs=0;int bad=0;
    for(size_t x=0;x<out.size();++x) {
        float got=FromBf16(out[x]);
        if(!std::isfinite(got)) {++bad;continue;}
        maxAbs=std::max(maxAbs,std::abs(got-ref[x]));
    }
    std::printf("y_l1_32 max_abs=%g bad=%d sample=%g/%g\n",
                maxAbs,bad,FromBf16(out[0]),ref[0]);
    for(int rb=0;rb<2;++rb) {
        std::printf("row_band %d:",rb);
        for(int vb=0;vb<8;++vb) {
            float tileMax=0;
            for(int i=0;i<16;++i)for(int v=0;v<16;++v) {
                int x=(rb*16+i)*V+vb*16+v;
                tileMax=std::max(tileMax,std::abs(FromBf16(out[x])-ref[x]));
            }
            std::printf(" %.4g",tileMax);
        }
        std::printf("\n");
    }
    if(basis) {
        int shown=0;
        for(int i=0;i<C;++i)for(int v=0;v<V;++v)
            if(std::abs(FromBf16(out[i*V+v]))>1e-4F && shown++<24)
                std::printf("nonzero (%d,%d)=%g\n",i,v,FromBf16(out[i*V+v]));
        std::printf("nonzero count=%d\n",shown);
    }
    CHECK(aclrtFree(dq));CHECK(aclrtFree(dh));CHECK(aclrtFree(dm));
    CHECK(aclrtFree(dc));CHECK(aclrtFree(da));CHECK(aclrtFree(do_));
    CHECK(aclrtBinaryUnLoad(binary));CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));CHECK(aclFinalize());
    return bad==0 && maxAbs<2e-4F ? 0 : 1;
}
