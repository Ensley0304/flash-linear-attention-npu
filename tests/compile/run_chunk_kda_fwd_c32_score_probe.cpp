// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Direct ACL S1 layout/numerical check. This is not a production launch.
#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int C = 32, K = 128;
float FromBf16(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t ToBf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}
#define CHECK(expr) do { auto e = (expr); if (e != ACL_SUCCESS) { \
    std::fprintf(stderr, "%s failed: %d %s\n", #expr, e, aclGetRecentErrMsg()); \
    return 2; } } while (false)
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3) return 2;
    const bool ones = argc == 3 && std::strcmp(argv[2],"ones")==0;
    const bool row = argc == 3 && std::strcmp(argv[2],"row")==0;
    const bool channel = argc == 3 && std::strcmp(argv[2],"channel")==0;
    const bool zeroq = argc == 3 && std::strcmp(argv[2],"zeroq")==0;
    const bool strong = argc == 3 && std::strcmp(argv[2],"strong")==0;
    if (argc==3 && !ones && !row && !channel && !zeroq && !strong) return 2;
    constexpr float scale = 0.08838834764831845F;
    std::vector<uint16_t> q(C*K), kp(C*K), km(C*K);
    for (int i=0; i<C; ++i) for (int k=0; k<K; ++k) {
        int x=i*K+k;
        float gate=strong ? -5.0F*(i+1) : -0.05F*(i+1);
        float anchor=strong ? -80.0F : -0.8F;
        q[x]=ToBf16(scale*0.02F*std::sin(x*0.013F)*std::exp(gate-anchor));
        kp[x]=ToBf16(0.02F*std::cos(x*0.017F)*std::exp(gate-anchor));
        km[x]=ToBf16(0.02F*std::cos(x*0.017F)*std::exp(anchor-gate));
        if (ones) q[x]=kp[x]=km[x]=ToBf16(1.0F);
        if (row) { q[x]=ToBf16(1.0F+i*0.01F); kp[x]=ToBf16(1.0F+i*0.01F);
            km[x]=ToBf16(1.0F+i*0.02F); }
        if (channel) { q[x]=kp[x]=ToBf16(1.0F+k*0.001F);
            km[x]=ToBf16(1.0F+k*0.002F); }
        if (zeroq) { q[x]=0; kp[x]=km[x]=ToBf16(1.0F); }
    }
    std::vector<float> output(2*C*C, NAN);
    CHECK(aclInit(nullptr)); CHECK(aclrtSetDevice(0));
    aclrtStream stream=nullptr; CHECK(aclrtCreateStream(&stream));
    aclrtBinHandle binary=nullptr; CHECK(aclrtBinaryLoadFromFile(argv[1],nullptr,&binary));
    aclrtFuncHandle function=nullptr;
    CHECK(aclrtBinaryGetFunction(binary,"chunk_kda_fwd_c32_score_compile_probe",&function));
    void *dq=nullptr,*dkp=nullptr,*dkm=nullptr,*do_=nullptr;
    CHECK(aclrtMalloc(&dq,q.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dkp,kp.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dkm,km.size()*2,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&do_,output.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(dq,q.size()*2,q.data(),q.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dkp,kp.size()*2,kp.data(),kp.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dkm,km.size()*2,km.data(),km.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(do_,output.size()*4,output.data(),output.size()*4,ACL_MEMCPY_HOST_TO_DEVICE));
    void *args[]={dq,dkp,dkm,do_};
    CHECK(aclrtLaunchKernelWithHostArgs(function,1,stream,nullptr,args,sizeof(args),nullptr,0));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(output.data(),output.size()*4,do_,output.size()*4,ACL_MEMCPY_DEVICE_TO_HOST));
    float maxAbs=0,maxRel=0;
    int worstKind=0,worstRow=0,worstCol=0;
    float worstGot=0,worstWant=0;
    int bad=0;
    for (int kind=0; kind<2; ++kind) for (int i=0; i<C; ++i)
        for (int j=0; j<=i; ++j) {
            double ref=0;
            for (int k=0;k<K;++k) ref += double(FromBf16((kind?q:kp)[i*K+k]))*
                                      double(FromBf16(km[j*K+k]));
            float got=output[kind*C*C+i*C+j];
            if (!std::isfinite(got)) { ++bad; continue; }
            float d=std::abs(got-float(ref));
            if (d>maxAbs) { maxAbs=d; worstKind=kind; worstRow=i;
                worstCol=j; worstGot=got; worstWant=float(ref); }
            maxRel=std::max(maxRel,d/(0.01F+std::abs(float(ref))));
        }
    // The upper-right tile is intentionally untouched; an S2 mask must not
    // treat it as meaningful data.
    int untouched=0;
    for (int kind=0;kind<2;++kind) for(int i=0;i<16;++i)
        for(int j=16;j<C;++j) untouched += std::isnan(output[kind*C*C+i*C+j]);
    std::printf("score32 max_abs=%g max_rel=%g bad=%d upper_untouched=%d/512\n",
                maxAbs,maxRel,bad,untouched);
    if (bad || maxRel>=0.05F) std::printf(
        "worst kind=%d row=%d col=%d got=%g want=%g\n",
        worstKind,worstRow,worstCol,worstGot,worstWant);
    CHECK(aclrtFree(dq)); CHECK(aclrtFree(dkp)); CHECK(aclrtFree(dkm)); CHECK(aclrtFree(do_));
    CHECK(aclrtBinaryUnLoad(binary)); CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0)); CHECK(aclFinalize());
    return bad==0 && untouched==512 && maxRel<0.05F ? 0 : 1;
}
