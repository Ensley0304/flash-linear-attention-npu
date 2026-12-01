// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Direct ACL check for S3 D and S8a/S8b L0C accumulation with BSND stride.
#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int C=32,K=128,V=128,Stride=512;
float FromBf16(uint16_t b) { uint32_t u=uint32_t(b)<<16;float f;
    std::memcpy(&f,&u,4);return f; }
uint16_t ToBf16(float f) { uint32_t u;std::memcpy(&u,&f,4);
    return uint16_t((u+0x7fffU+((u>>16)&1U))>>16); }
#define CHECK(expr) do { auto e=(expr); if(e!=ACL_SUCCESS) { \
    std::fprintf(stderr,"%s failed: %d %s\n",#expr,e,aclGetRecentErrMsg()); \
    return 2; } } while(false)
}

int main(int argc,char **argv) {
    if(argc!=2 && argc!=3) return 2;
    bool ones=argc==3;
    std::vector<uint16_t> q(C*K),k(C*K),h(K*V),a(C*C),y(C*V);
    for(size_t i=0;i<q.size();++i) {
        q[i]=ToBf16(0.02F*std::sin(float(i)*0.013F));
        k[i]=ToBf16(0.02F*std::cos(float(i)*0.017F));
    }
    for(size_t i=0;i<h.size();++i)
        h[i]=ToBf16(0.03F*std::sin(float(i)*0.009F));
    for(size_t i=0;i<a.size();++i)
        a[i]=ToBf16(0.02F*std::cos(float(i)*0.033F));
    for(size_t i=0;i<y.size();++i)
        y[i]=ToBf16(0.02F*std::sin(float(i)*0.021F));
    if(ones) {
        std::fill(q.begin(),q.end(),ToBf16(1.0F));
        std::fill(k.begin(),k.end(),ToBf16(1.0F));
        std::fill(h.begin(),h.end(),ToBf16(1.0F));
        std::fill(a.begin(),a.end(),ToBf16(1.0F));
        std::fill(y.begin(),y.end(),ToBf16(1.0F));
    }
    std::vector<float> d(C*V,NAN),dRef(C*V),oRef(C*V);
    std::vector<uint16_t> out(C*Stride,0x7fc0U);
    for(int i=0;i<C;++i) for(int v=0;v<V;++v) {
        double dp=0,e=0,z=0;
        for(int kk=0;kk<K;++kk) {
            float state=FromBf16(h[kk*V+v]);
            dp+=double(FromBf16(k[i*K+kk]))*state;
            e+=double(FromBf16(q[i*K+kk]))*state;
        }
        for(int j=0;j<C;++j)
            z+=double(FromBf16(a[i*C+j]))*FromBf16(y[j*V+v]);
        dRef[i*V+v]=float(dp);
        oRef[i*V+v]=float(e+z);
    }
    CHECK(aclInit(nullptr));CHECK(aclrtSetDevice(0));
    aclrtStream stream=nullptr;CHECK(aclrtCreateStream(&stream));
    aclrtBinHandle binary=nullptr;CHECK(aclrtBinaryLoadFromFile(argv[1],nullptr,&binary));
    aclrtFuncHandle function=nullptr;
    CHECK(aclrtBinaryGetFunction(binary,"chunk_kda_fwd_c32_projection_probe",&function));
    void *dq=nullptr,*dk=nullptr,*dh=nullptr,*da=nullptr,*dy=nullptr,*dd=nullptr,*do_=nullptr;
    CHECK(aclrtMalloc(&dq,q.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dk,k.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dh,h.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&da,a.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dy,y.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dd,d.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&do_,out.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(dq,q.size()*2,q.data(),q.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dk,k.size()*2,k.data(),k.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dh,h.size()*2,h.data(),h.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(da,a.size()*2,a.data(),a.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dy,y.size()*2,y.data(),y.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dd,d.size()*4,d.data(),d.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(do_,out.size()*2,out.data(),out.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    void *args[]={dq,dk,dh,da,dy,dd,do_};
    CHECK(aclrtLaunchKernelWithHostArgs(function,1,stream,nullptr,args,sizeof(args),nullptr,0));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(d.data(),d.size()*4,dd,d.size()*4,ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK(aclrtMemcpy(out.data(),out.size()*2,do_,out.size()*2,ACL_MEMCPY_DEVICE_TO_HOST));
    float maxD=0,maxO=0;int bad=0,spilled=0;
    for(int i=0;i<C;++i) {
        for(int v=0;v<V;++v) {
            float got=FromBf16(out[i*Stride+v]);
            if(!std::isfinite(got)||!std::isfinite(d[i*V+v])) {++bad;continue;}
            maxD=std::max(maxD,std::abs(d[i*V+v]-dRef[i*V+v]));
            maxO=std::max(maxO,std::abs(got-oRef[i*V+v]));
        }
        for(int v=V;v<Stride;++v) spilled+=out[i*Stride+v]!=0x7fc0U;
    }
    std::printf("projection32 max_d_abs=%g max_o_abs=%g bad=%d spilled=%d\n",
                maxD,maxO,bad,spilled);
    std::printf("samples D=%g/%g,%g/%g O=%g/%g,%g/%g\n",
        d[0],dRef[0],d[16*V],dRef[16*V],
        FromBf16(out[0]),oRef[0],FromBf16(out[16*Stride]),oRef[16*V]);
    CHECK(aclrtFree(dq));CHECK(aclrtFree(dk));CHECK(aclrtFree(dh));
    CHECK(aclrtFree(da));CHECK(aclrtFree(dy));CHECK(aclrtFree(dd));CHECK(aclrtFree(do_));
    CHECK(aclrtBinaryUnLoad(binary));CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));CHECK(aclFinalize());
    return bad==0 && spilled==0 && maxD<1e-4F && maxO<2e-4F ? 0 : 1;
}
