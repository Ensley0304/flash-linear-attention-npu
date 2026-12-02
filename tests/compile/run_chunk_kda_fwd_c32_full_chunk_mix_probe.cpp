// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Direct ACL one-launch check of the full S0-S8b one-chunk dataflow.
#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int C=32,K=128,V=128,H=4,HEAD=1,CHUNKS=2,T=C*CHUNKS;
constexpr int P=0,MA=48*1024,CORR=52*1024,SCORE=60*1024,D=68*1024,
    DELTA=84*1024,STATE=148*1024,RECORD=180*1024;
float FromBf16(uint16_t b) { uint32_t u=uint32_t(b)<<16;float f;
    std::memcpy(&f,&u,4);return f; }
uint16_t ToBf16(float f) { uint32_t u;std::memcpy(&u,&f,4);
    return uint16_t((u+0x7fffU+((u>>16)&1U))>>16); }
#define CHECK(expr) do { auto e=(expr); if(e!=ACL_SUCCESS) { \
    std::fprintf(stderr,"%s failed: %d %s\n",#expr,e,aclGetRecentErrMsg()); \
    return 2; } } while(false)
struct Buffer {void *device=nullptr;size_t bytes=0;};
int Upload(Buffer &b,const void *data,size_t bytes) {
    b.bytes=bytes;auto e=aclrtMalloc(&b.device,bytes,ACL_MEM_MALLOC_HUGE_FIRST);
    if(e!=ACL_SUCCESS) return e;
    return aclrtMemcpy(b.device,bytes,data,bytes,ACL_MEMCPY_HOST_TO_DEVICE);
}
}

int main(int argc,char **argv) {
    if(argc!=2)return 2;
    std::vector<uint16_t> q(T*H*K),k(T*H*K),v(T*H*V),out(T*H*V,0);
    std::vector<float> g(T*H*K),beta(T*H),aLog(H),dtBias(H*K),
        initial(K*V),final(K*V,-999);
    std::vector<uint8_t> record(RECORD*CHUNKS,0);
    for(int t=0;t<T;++t) for(int h=0;h<H;++h) {
        beta[t*H+h]=0.4F+0.02F*std::sin(t*0.15F+h);
        for(int c=0;c<K;++c) {
            size_t idx=(t*H+h)*K+c;
            q[idx]=ToBf16(0.08F*std::sin(float(idx)*0.013F));
            k[idx]=ToBf16(0.07F*std::cos(float(idx)*0.017F));
            v[idx]=ToBf16(0.04F*std::sin(float(idx)*0.019F));
            g[idx]=0.1F*std::sin(float(idx)*0.009F);
        }
    }
    for(int h=0;h<H;++h) {
        aLog[h]=0.02F*h;
        for(int c=0;c<K;++c) dtBias[h*K+c]=-1.5F+0.01F*std::sin(c*0.1F);
    }
    for(int i=0;i<K*V;++i) initial[i]=0.005F*std::sin(i*0.023F);
    CHECK(aclInit(nullptr));CHECK(aclrtSetDevice(0));
    aclrtStream stream=nullptr;CHECK(aclrtCreateStream(&stream));
    aclrtBinHandle binary=nullptr;CHECK(aclrtBinaryLoadFromFile(argv[1],nullptr,&binary));
    aclrtFuncHandle function=nullptr;
    CHECK(aclrtBinaryGetFunction(binary,"chunk_kda_fwd_c32_full_chunk_mix_probe",&function));
    Buffer dq,dk,dv,dg,db,da,dd,di,dr,do_,df;
    CHECK(Upload(dq,q.data(),q.size()*2));CHECK(Upload(dk,k.data(),k.size()*2));
    CHECK(Upload(dv,v.data(),v.size()*2));CHECK(Upload(dg,g.data(),g.size()*4));
    CHECK(Upload(db,beta.data(),beta.size()*4));CHECK(Upload(da,aLog.data(),aLog.size()*4));
    CHECK(Upload(dd,dtBias.data(),dtBias.size()*4));
    CHECK(Upload(di,initial.data(),initial.size()*4));
    CHECK(Upload(dr,record.data(),record.size()));CHECK(Upload(do_,out.data(),out.size()*2));
    CHECK(Upload(df,final.data(),final.size()*4));
    void *args[]={dq.device,dk.device,dv.device,dg.device,db.device,da.device,
                  dd.device,di.device,dr.device,do_.device,df.device};
    CHECK(aclrtLaunchKernelWithHostArgs(function,1,stream,nullptr,args,sizeof(args),nullptr,0));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(record.data(),record.size(),dr.device,record.size(),ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK(aclrtMemcpy(out.data(),out.size()*2,do_.device,out.size()*2,ACL_MEMCPY_DEVICE_TO_HOST));
    CHECK(aclrtMemcpy(final.data(),final.size()*4,df.device,final.size()*4,ACL_MEMCPY_DEVICE_TO_HOST));
    std::vector<uint16_t> cRef(C*V),yRef(C*V),previousState(K*V);
    std::vector<float> dRef(C*V),eRef(C*V),gamma(K);
    for(int i=0;i<K*V;++i) previousState[i]=ToBf16(initial[i]);
    float maxD=0,maxC=0,maxDelta=0,maxState=0,maxOut=0,maxFinal=0;
    int bad=0,spill=0;
    for(int chunk=0;chunk<CHUNKS;++chunk) {
    const uint8_t *rec=record.data()+chunk*RECORD;
    auto p=reinterpret_cast<const uint16_t *>(rec+P);
    auto ma=reinterpret_cast<const uint16_t *>(rec+MA);
    auto corr=reinterpret_cast<const uint16_t *>(rec+CORR);
    auto d=reinterpret_cast<const float *>(rec+D);
    auto delta=reinterpret_cast<const float *>(rec+DELTA);
    auto state=reinterpret_cast<const uint16_t *>(rec+STATE);
    for(int key=0;key<K;++key) {
        float prefix=0;
        for(int t=0;t<C;++t) {
            int src=((chunk*C+t)*H+HEAD)*K+key;
            float raw=g[src]+dtBias[HEAD*K+key];
            prefix+=-5.0F/(1+std::exp(-std::exp(aLog[HEAD])*raw));
        }
        gamma[key]=std::exp(prefix);
    }
    for(int t=0;t<C;++t) for(int c=0;c<V;++c) {
        double projected=0,history=0;
        for(int key=0;key<K;++key) {
            float h0=FromBf16(previousState[key*V+c]);
            projected+=double(FromBf16(p[4*C*K+t*K+key]))*h0;
            history+=double(FromBf16(p[3*C*K+t*K+key]))*h0;
        }
        dRef[t*V+c]=float(projected);
        eRef[t*V+c]=float(history);
        float betaSig=1/(1+std::exp(-beta[t*H+HEAD]));
        // S4 consumes the actual FP32 S3 handoff. Compare S3 against the
        // independent projection above, then isolate S4's own cast boundary.
        cRef[t*V+c]=ToBf16(betaSig*(FromBf16(v[((chunk*C+t)*H+HEAD)*V+c])-d[t*V+c]));
        maxD=std::max(maxD,std::abs(d[t*V+c]-dRef[t*V+c]));
        maxC=std::max(maxC,std::abs(FromBf16(corr[t*V+c])-FromBf16(cRef[t*V+c])));
    }
    for(int t=0;t<C;++t) for(int c=0;c<V;++c) {
        double sum=0;
        for(int j=0;j<C;++j)
            sum+=double(FromBf16(ma[t*C+j]))*FromBf16(cRef[j*V+c]);
        yRef[t*V+c]=ToBf16(float(sum));
        double outSum=0;
        for(int j=0;j<C;++j)
            outSum+=double(FromBf16(ma[C*C+t*C+j]))*FromBf16(yRef[j*V+c]);
        float expected=FromBf16(ToBf16(float(outSum)+eRef[t*V+c]));
        float got=FromBf16(out[((chunk*C+t)*H+HEAD)*V+c]);
        if(!std::isfinite(got))++bad;
        maxOut=std::max(maxOut,std::abs(got-expected));
        for(int h=0;h<H;++h)if(h!=HEAD && out[((chunk*C+t)*H+h)*V+c]!=0)++spill;
    }
    for(int key=0;key<K;++key) for(int c=0;c<V;++c) {
        double sum=0;
        for(int t=0;t<C;++t)
            sum+=double(FromBf16(p[5*C*K+t*K+key]))*FromBf16(yRef[t*V+c]);
        float expected=float(sum);
        float stateExpected=FromBf16(ToBf16(
            gamma[key]*FromBf16(previousState[key*V+c])+expected));
        int idx=key*V+c;
        maxDelta=std::max(maxDelta,std::abs(delta[idx]-expected));
        maxState=std::max(maxState,std::abs(FromBf16(state[idx])-stateExpected));
        if(chunk==CHUNKS-1) {
            maxFinal=std::max(maxFinal,std::abs(final[idx]-stateExpected));
            if(!std::isfinite(final[idx]))++bad;
        }
    }
    std::copy(state,state+K*V,previousState.begin());
    }
    std::printf("full_chunk_mix max_d=%g max_corr=%g max_delta=%g max_state=%g max_out=%g max_final=%g bad=%d spill=%d\n",
                maxD,maxC,maxDelta,maxState,maxOut,maxFinal,bad,spill);
    for(Buffer *b:{&dq,&dk,&dv,&dg,&db,&da,&dd,&di,&dr,&do_,&df})CHECK(aclrtFree(b->device));
    CHECK(aclrtBinaryUnLoad(binary));CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));CHECK(aclFinalize());
    // The sigmoid approximation can put a BF16 Ccorr value on the other
    // side of a rounding midpoint; 0.000244141 is one BF16 ULP here.
    // This local stage threshold is not the four-case product precision gate.
    return bad==0 && spill==0 && maxD<1e-5F && maxC<=0.00025F &&
           maxDelta<1e-3F && maxState<1e-3F && maxOut<1e-3F && maxFinal<1e-3F ? 0:1;
}
