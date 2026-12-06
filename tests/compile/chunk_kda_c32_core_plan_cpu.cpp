// Physical-worker coverage and logical lease/epoch audit using actual decoders.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>
#define __aicore__
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_core_plan.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_host/native/chunk_kda_c32_control.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_cu_schedule.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_cu_split_schedule.h"
using namespace KdaC32Core;
using namespace KdaForward::Arch22::Chunk32;
struct Job {uint32_t head,chunk,task,local;};
uint64_t cases=0,jobs=0,checks=0;
Job decode(Family f,uint32_t id,uint32_t a,uint32_t b,uint32_t h) {
    if(f==Family::H4Cu){auto j=CuSchedule::Decode(id,a,b);return {j.head,j.chunk,j.task,j.local};}
    if(f==Family::H8Cu){auto j=CuSplitSchedule::Decode(id,a,b);return {j.head,j.chunk,j.task,j.local};}
    return {id%h,id/h,id%h,id/h};
}
void coverage(Family family,uint32_t active,uint32_t n,uint32_t a=0,uint32_t b=0) {
    const auto p=Geometry(family,active);
    const bool cu=family==Family::H4Cu || family==Family::H8Cu;
    const uint32_t h=family==Family::H4Cu || family==Family::H4Dense ? 4:8,total=h*n;
    assert(p.scoreAic+p.consumerAic==active && p.prepareAiv+p.consumerAiv==2*active);
    std::vector<Job> mapping;mapping.reserve(total);
    std::vector<uint32_t> output(total),next(p.logicalTasks);
    std::vector<uint32_t> epochs(p.logicalTasks*p.slots),last(p.logicalTasks*p.slots);
    for(uint32_t f=0;f<total;++f) {
        const auto j=decode(family,f,a,b,h);mapping.push_back(j);
        assert(j.head<h && j.chunk<n && j.task<p.logicalTasks);
        assert(!output[j.chunk*h+j.head]++ && j.local==next[j.task]++);
        if(cu) {
            const uint32_t encoded=h==4?CuSchedule::Encode(j.chunk,j.head,b):CuSplitSchedule::Encode(j.chunk,j.head,b);
            assert(encoded==f);
        }
        const uint32_t index=j.task*p.slots+j.local%p.slots,epoch=j.local/p.slots+1;
        assert(epochs[index]+1==epoch);
        // Each ring credit follows all band readers of the previous epoch.
        if(j.local>=p.slots)assert(last[index]==p.valueBands && mapping[f-h*p.slots].local<j.local);
        epochs[index]=epoch;last[index]=0;
        for(uint32_t band=0;band<p.valueBands;++band)++last[index];
        assert(last[index]==p.valueBands);
        ++jobs;
    }
    assert(std::all_of(output.begin(),output.end(),[](auto v){return v==1;}));
    for(uint32_t workers : {uint32_t(p.scoreAic),uint32_t(p.prepareAiv)}) {
        std::vector<uint32_t> seen(total);
        for(uint32_t worker=0;worker<workers;++worker)
            for(uint32_t f=worker,iteration=0;f<total;f+=workers,++iteration) {
                assert(!seen[f]++);
                if(family==Family::H4Cu && workers==p.scoreAic) {
                    const auto j=mapping[f];const auto encoded=CuSchedule::Encode(j.chunk,j.head,b);
                    assert(((encoded/p.scoreAic)&1)==(iteration&1));
                }
                ++checks;
            }
        assert(std::all_of(seen.begin(),seen.end(),[](auto v){return v==1;}));
    }
    // Initialization and state ownership follow the same P offset as compute.
    std::vector<uint32_t> state(p.consumerAic);
    for(uint32_t group=p.scoreAic;group<active;++group) {
        const uint32_t ordinal=group-p.scoreAic;assert(!state[ordinal]++);
        if(cu)assert(ordinal%h<h && ordinal/h<2);
        else assert(ordinal/p.valueBands<h && ordinal%p.valueBands<p.valueBands);
    }
    ++cases;
}
int main() {
    unsetenv("KDA_A3_C32_NATIVE");unsetenv("KDA_C32_CORE_MODE");unsetenv("KDA_C32_ACTIVE_AIC");
    const auto automatic=ReadControl();assert(automatic.enabled && !automatic.frozen && automatic.valid && automatic.requested==0);
    setenv("KDA_C32_CORE_MODE","frozen",1);const auto frozen=ReadControl();assert(frozen.frozen);
    assert(frozen.CacheIdentity()!=automatic.CacheIdentity());
    setenv("KDA_C32_CORE_MODE","core",1);setenv("KDA_C32_ACTIVE_AIC","20",1);
    const auto twenty=ReadControl();assert(twenty.requested==20 && twenty.CacheIdentity()!=automatic.CacheIdentity());
    setenv("KDA_C32_ACTIVE_AIC","24",1);assert(ReadControl().CacheIdentity()!=twenty.CacheIdentity());
    setenv("KDA_C32_ACTIVE_AIC","21",1);assert(!ReadControl().valid);
    setenv("KDA_A3_C32_NATIVE","0",1);assert(!ReadControl().enabled);
    unsetenv("KDA_A3_C32_NATIVE");unsetenv("KDA_C32_CORE_MODE");unsetenv("KDA_C32_ACTIVE_AIC");
    // Actual public Host query receipt: actual-host-capacity-v4.json.
    Capabilities actual{2201,20,40,196352,524032,65536,65536,131072};
    Plan result{};
    for(uint32_t family=1;family<=4;++family) {
        const auto f=Family(family);assert(Select(actual,f,0,result)&&result.activeAic==20);
        assert(!Select(actual,f,24,result));
        auto future=actual;future.aic=24;future.aiv=48;
        assert(Select(future,f,0,result)&&result.activeAic==20);
        assert(Select(future,f,24,result)&&result.activeAic==24);
        for(uint32_t bad : {1U,19U,21U,22U,25U,48U})assert(!Select(future,f,bad,result));
        for(uint32_t field=0;field<8;++field) {
            auto bad=actual;
            switch(field) {
                case 0:bad.arch=0;break;case 1:bad.aic=19;break;case 2:bad.aiv=39;break;
                case 3:bad.ub=RequiredUb-1;break;case 4:bad.l1=200*1024-1;break;
                case 5:bad.l0a=64*1024-1;break;case 6:bad.l0b=56*1024-1;break;
                case 7:bad.l0c=128*1024-1;break;
            }
            assert(!Select(bad,f,20,result));
        }
    }
    assert(!Select(actual,Family(0),0,result));assert(!Select(actual,Family(5),0,result));
    for(uint32_t active : {20U,24U}) {
        for(uint32_t n : {1U,2U,3U,4U,7U,8U,9U,21U,31U,32U,33U,256U,384U,512U,768U,1024U,2048U,4096U}) {
            coverage(Family::H4Dense,active,n);coverage(Family::H8Dense,active,n);
        }
        for(uint32_t n=4;n<=64;++n)for(uint32_t b=2;b<=n/2;++b)for(uint32_t a=1;a<b;++a) {
            coverage(Family::H4Cu,active,n,a,b);coverage(Family::H8Cu,active,n,a,b);
        }
        for(uint32_t n : {256U,384U,512U,768U,1024U,2048U,4096U,4098U})
            for(auto ab : {std::pair<uint32_t,uint32_t>{1,2},{n/8,3*n/8},{1,n/2},{n/2-1,n/2}}) {
                coverage(Family::H4Cu,active,n,ab.first,ab.second);
                coverage(Family::H8Cu,active,n,ab.first,ab.second);
            }
    }
    std::cout<<"{\"cases\":"<<cases<<",\"jobs\":"<<jobs<<",\"physical_worker_visits\":"<<checks
        <<",\"packet_bytes\":"<<sizeof(Packet)<<",\"real24_device_test\":false}\n";
}
