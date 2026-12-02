// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Direct ACL check for the two-AIV S0 -> AIC S1 -> single-AIV S2 handshake.
#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int C=32,K=128,H=4,HEAD=1;
constexpr int P_ELEMENTS=6*C*K;
float FromBf16(uint16_t b) { uint32_t u=uint32_t(b)<<16;float f;
    std::memcpy(&f,&u,4);return f; }
uint16_t ToBf16(float f) { uint32_t u;std::memcpy(&u,&f,4);
    return uint16_t((u+0x7fffU+((u>>16)&1U))>>16); }
#define CHECK(expr) do { auto e=(expr); if(e!=ACL_SUCCESS) { \
    std::fprintf(stderr,"%s failed: %d %s\n",#expr,e,aclGetRecentErrMsg()); \
    return 2; } } while(false)
struct Buffer { void *device=nullptr; size_t bytes=0; };
int Upload(Buffer &b,const void *data,size_t bytes) {
    b.bytes=bytes;
    auto e=aclrtMalloc(&b.device,bytes,ACL_MEM_MALLOC_HUGE_FIRST);
    if(e!=ACL_SUCCESS) return e;
    return aclrtMemcpy(b.device,bytes,data,bytes,ACL_MEMCPY_HOST_TO_DEVICE);
}
}

int main(int argc,char **argv) {
    if(argc!=2) return 2;
    std::vector<uint16_t> q(C*H*K),k(C*H*K),p(P_ELEMENTS,0);
    std::vector<float> g(C*H*K),beta(C*H),aLog(H),dtBias(H*K),score(2*C*C,-999.0F);
    std::vector<uint16_t> ma(2*C*C,0);
    for(int t=0;t<C;++t) for(int h=0;h<H;++h) {
        beta[t*H+h]=0.4F+0.02F*std::sin(t*0.15F+h);
        for(int c=0;c<K;++c) {
            size_t idx=(t*H+h)*K+c;
            q[idx]=ToBf16(0.08F*std::sin(float(idx)*0.013F));
            k[idx]=ToBf16(0.07F*std::cos(float(idx)*0.017F));
            g[idx]=0.1F*std::sin(float(idx)*0.009F);
        }
    }
    for(int h=0;h<H;++h) {
        aLog[h]=0.02F*h;
        for(int c=0;c<K;++c) dtBias[h*K+c]=-1.5F+0.01F*std::sin(c*0.1F);
    }
    CHECK(aclInit(nullptr));CHECK(aclrtSetDevice(0));
    aclrtStream stream=nullptr;CHECK(aclrtCreateStream(&stream));
    aclrtBinHandle binary=nullptr;CHECK(aclrtBinaryLoadFromFile(argv[1],nullptr,&binary));
    aclrtFuncHandle function=nullptr;
    CHECK(aclrtBinaryGetFunction(binary,"chunk_kda_fwd_c32_prepare_score_solve_mix_probe",&function));
    Buffer dq,dk,dg,db,da,dd,dp,ds,dm;
    CHECK(Upload(dq,q.data(),q.size()*2));CHECK(Upload(dk,k.data(),k.size()*2));
    CHECK(Upload(dg,g.data(),g.size()*4));CHECK(Upload(db,beta.data(),beta.size()*4));
    CHECK(Upload(da,aLog.data(),aLog.size()*4));CHECK(Upload(dd,dtBias.data(),dtBias.size()*4));
    CHECK(Upload(dp,p.data(),p.size()*2));CHECK(Upload(ds,score.data(),score.size()*4));
    CHECK(Upload(dm,ma.data(),ma.size()*2));
    void *args[]={dq.device,dk.device,dg.device,db.device,da.device,dd.device,
                  dp.device,ds.device,dm.device};
    CHECK(aclrtLaunchKernelWithHostArgs(function,1,stream,nullptr,args,sizeof(args),nullptr,0));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(p.data(),p.size()*2,dp.device,p.size()*2,ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK(aclrtMemcpy(score.data(),score.size()*4,ds.device,score.size()*4,ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK(aclrtMemcpy(ma.data(),ma.size()*2,dm.device,ma.size()*2,ACL_MEMCPY_DEVICE_TO_HOST));
    float maxP=0,maxPAbs=0,maxScore=0,maxM=0,maxA=0;
    int maxPField=-1,maxPIndex=-1,bad=0;
    std::vector<float> prefix(C*K),normQ(C*K),normK(C*K),betaSig(C),refM(C*C,0),refA(C*C,0);
    for(int t=0;t<C;++t) {
        double sqQ=0,sqK=0;
        for(int c=0;c<K;++c) {
            size_t src=(t*H+HEAD)*K+c;
            float x=FromBf16(q[src]),y=FromBf16(k[src]);
            sqQ+=double(x)*x;sqK+=double(y)*y;
        }
        for(int c=0;c<K;++c) {
            size_t src=(t*H+HEAD)*K+c;
            float x=FromBf16(q[src]),y=FromBf16(k[src]);
            normQ[t*K+c]=x/std::sqrt(float(sqQ)+1e-6F);
            normK[t*K+c]=y/std::sqrt(float(sqK)+1e-6F);
            float raw=g[src]+dtBias[HEAD*K+c];
            float gate=-5.0F/(1+std::exp(-std::exp(aLog[HEAD])*raw));
            prefix[t*K+c]=(t?prefix[(t-1)*K+c]:0)+gate;
        }
        betaSig[t]=1/(1+std::exp(-beta[t*H+HEAD]));
    }
    constexpr float scale=0.08838834764831845F;
    for(int t=0;t<C;++t) for(int c=0;c<K;++c) {
        float G=prefix[t*K+c],last=prefix[(C-1)*K+c],anchor=last*0.5F;
        float expected[6]={
            scale*normQ[t*K+c]*std::exp(G-anchor),
            normK[t*K+c]*std::exp(G-anchor),
            normK[t*K+c]*std::exp(anchor-G),
            scale*normQ[t*K+c]*std::exp(G),
            normK[t*K+c]*std::exp(G),
            normK[t*K+c]*std::exp(last-G),
        };
        for(int field=0;field<6;++field) {
            float got=FromBf16(p[field*C*K+t*K+c]);
            float want=FromBf16(ToBf16(expected[field]));
            if(!std::isfinite(got)) {++bad;continue;}
            float diff=std::abs(got-want);
            if(diff>maxPAbs) {maxPAbs=diff;maxPField=field;maxPIndex=t*K+c;}
            maxP=std::max(maxP,diff/std::max(1e-6F,std::abs(want)));
        }
    }
#if defined(KDA_PROBE_S0_ONLY)
    std::printf("prepare_s0_only max_p_rel=%g max_p_abs=%g field=%d index=%d bad=%d\n",maxP,maxPAbs,maxPField,maxPIndex,bad);
    for(Buffer *b:{&dq,&dk,&dg,&db,&da,&dd,&dp,&ds,&dm}) CHECK(aclrtFree(b->device));
    CHECK(aclrtBinaryUnLoad(binary));CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));CHECK(aclFinalize());
    return bad==0 && maxP<0.02F ? 0:1;
#endif
    for(int i=0;i<C;++i) for(int j=0;j<=i;++j) {
        double b=0,a=0;
        for(int c=0;c<K;++c) {
            b+=double(FromBf16(p[1*C*K+i*K+c]))*FromBf16(p[2*C*K+j*K+c]);
            a+=double(FromBf16(p[0*C*K+i*K+c]))*FromBf16(p[2*C*K+j*K+c]);
        }
        maxScore=std::max(maxScore,std::abs(score[i*C+j]-float(b)));
        maxScore=std::max(maxScore,std::abs(score[C*C+i*C+j]-float(a)));
        refA[i*C+j]=float(a);
        if(i==j) refM[i*C+j]=1;
        else {
            double sum=0;
            for(int k0=j;k0<i;++k0)
                sum+=double(betaSig[i])*score[i*C+k0]*refM[k0*C+j];
            refM[i*C+j]=float(-sum);
        }
    }
#if defined(KDA_PROBE_S0_S1_ONLY)
    std::printf("prepare_s0_s1 max_p_rel=%g max_score_abs=%g bad=%d\n",maxP,maxScore,bad);
    for(Buffer *b:{&dq,&dk,&dg,&db,&da,&dd,&dp,&ds,&dm}) CHECK(aclrtFree(b->device));
    CHECK(aclrtBinaryUnLoad(binary));CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));CHECK(aclFinalize());
    return bad==0 && maxP<0.02F && maxScore<0.02F ? 0:1;
#endif
    for(int i=0;i<C*C;++i) {
        maxM=std::max(maxM,std::abs(FromBf16(ma[i])-refM[i]));
        maxA=std::max(maxA,std::abs(FromBf16(ma[C*C+i])-refA[i]));
    }
    std::printf("prepare_score_solve_mix max_p_rel=%g max_p_abs=%g field=%d index=%d max_score_abs=%g max_m_abs=%g max_a_abs=%g bad=%d\n",
                maxP,maxPAbs,maxPField,maxPIndex,maxScore,maxM,maxA,bad);
    for(Buffer *b:{&dq,&dk,&dg,&db,&da,&dd,&dp,&ds,&dm}) CHECK(aclrtFree(b->device));
    CHECK(aclrtBinaryUnLoad(binary));CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));CHECK(aclFinalize());
    return bad==0 && maxP<0.02F && maxScore<0.02F && maxM<0.02F && maxA<0.02F ? 0:1;
}
