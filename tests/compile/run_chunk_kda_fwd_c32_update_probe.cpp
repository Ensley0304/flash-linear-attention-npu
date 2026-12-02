// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Direct ACL numerical check for S4 correction and S7 state recurrence.
#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int Half=16,StateRows=64,V=128;
float FromBf16(uint16_t b) { uint32_t u=uint32_t(b)<<16;float f;
    std::memcpy(&f,&u,4);return f; }
uint16_t ToBf16(float f) { uint32_t u;std::memcpy(&u,&f,4);
    return uint16_t((u+0x7fffU+((u>>16)&1U))>>16); }
#define CHECK(expr) do { auto e=(expr); if(e!=ACL_SUCCESS) { \
    std::fprintf(stderr,"%s failed: %d %s\n",#expr,e,aclGetRecentErrMsg()); \
    return 2; } } while(false)
}

int main(int argc,char **argv) {
    if(argc!=2) return 2;
    std::vector<uint16_t> value(Half*V),state(StateRows*V);
    std::vector<float> d(Half*V),beta(Half),delta(StateRows*V),gamma(StateRows);
    std::vector<uint16_t> corr(Half*V),next(StateRows*V);
    for(size_t i=0;i<value.size();++i) {
        value[i]=ToBf16(0.05F*std::sin(float(i)*0.019F));
        d[i]=0.01F*std::cos(float(i)*0.013F);
    }
    for(int i=0;i<Half;++i) beta[i]=0.1F+0.8F*i/(Half-1);
    for(size_t i=0;i<state.size();++i) {
        state[i]=ToBf16(0.03F*std::sin(float(i)*0.007F));
        delta[i]=0.001F*std::cos(float(i)*0.011F);
    }
    for(int i=0;i<StateRows;++i) gamma[i]=std::exp(-0.03F*i);
    gamma[StateRows-1]=0.0F;
    CHECK(aclInit(nullptr));CHECK(aclrtSetDevice(0));
    aclrtStream stream=nullptr;CHECK(aclrtCreateStream(&stream));
    aclrtBinHandle binary=nullptr;CHECK(aclrtBinaryLoadFromFile(argv[1],nullptr,&binary));
    aclrtFuncHandle function=nullptr;
    CHECK(aclrtBinaryGetFunction(binary,"chunk_kda_fwd_c32_update_probe",&function));
    void *dv=nullptr,*dd=nullptr,*db=nullptr,*dh=nullptr,*de=nullptr,*dg=nullptr,*dc=nullptr,*dn=nullptr;
    CHECK(aclrtMalloc(&dv,value.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dd,d.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&db,beta.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dh,state.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&de,delta.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dg,gamma.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dc,corr.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dn,next.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(dv,value.size()*2,value.data(),value.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dd,d.size()*4,d.data(),d.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(db,beta.size()*4,beta.data(),beta.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dh,state.size()*2,state.data(),state.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(de,delta.size()*4,delta.data(),delta.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dg,gamma.size()*4,gamma.data(),gamma.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
    void *args[]={dv,dd,db,dh,de,dg,dc,dn};
    CHECK(aclrtLaunchKernelWithHostArgs(function,1,stream,nullptr,args,sizeof(args),nullptr,0));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(corr.data(),corr.size()*2,dc,corr.size()*2,ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK(aclrtMemcpy(next.data(),next.size()*2,dn,next.size()*2,ACL_MEMCPY_DEVICE_TO_HOST));
    float maxC=0,maxS=0;int bad=0;
    for(int i=0;i<Half;++i) for(int v=0;v<V;++v) {
        int x=i*V+v;float got=FromBf16(corr[x]);
        float want=beta[i]*(FromBf16(value[x])-d[x]);
        if(!std::isfinite(got)) {++bad;continue;}
        maxC=std::max(maxC,std::abs(got-want));
    }
    for(int i=0;i<StateRows;++i) for(int v=0;v<V;++v) {
        int x=i*V+v;float got=FromBf16(next[x]);
        float want=gamma[i]*FromBf16(state[x])+delta[x];
        if(!std::isfinite(got)) {++bad;continue;}
        maxS=std::max(maxS,std::abs(got-want));
    }
    std::printf("update32 max_corr_abs=%g max_state_abs=%g bad=%d\n",maxC,maxS,bad);
    CHECK(aclrtFree(dv));CHECK(aclrtFree(dd));CHECK(aclrtFree(db));CHECK(aclrtFree(dh));
    CHECK(aclrtFree(de));CHECK(aclrtFree(dg));CHECK(aclrtFree(dc));CHECK(aclrtFree(dn));
    CHECK(aclrtBinaryUnLoad(binary));CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));CHECK(aclFinalize());
    return bad==0 && maxC<0.001F && maxS<0.001F ? 0 : 1;
}
