#pragma once
#if defined(KDA_POOL_CAUSAL_TRACE)
#include "chunk_kda_fwd_32_pool.h"
namespace KdaForward::Arch22::Chunk32 {
constexpr uint32_t PoolTraceSamples=8,PoolTraceStride=1024;
__aicore__ inline uint32_t PoolTraceSample(uint32_t n,uint32_t count) {
    const uint32_t points[8]={8,23,128,143,512,527,count>1?count-2:0,count-1};
    for(uint32_t i=0;i<8;++i)if(n==points[i])return i;
    return 8;
}
struct PoolLocalTrace {
    uint32_t data[48];bool active=false;GM_ADDR target{};
    __aicore__ inline PoolLocalTrace(GM_ADDR tail,uint32_t group,uint32_t lane,
        uint32_t ordinal,uint32_t count,uint32_t head,uint32_t chunk,uint32_t role) {
        const uint32_t sample=PoolTraceSample(ordinal,count);active=sample<8;
        if(!active)return;
        for(uint32_t i=0;i<48;++i)data[i]=0;
        data[0]=0x504f4f4c;data[1]=group;data[2]=lane;data[3]=ordinal;
        data[4]=head;data[5]=chunk;data[6]=role;data[7]=count;
        target=tail+((group*3+lane)*8+sample)*1024;Mark(0);
    }
    __aicore__ inline void Mark(uint32_t field){if(active)data[8+field]=uint32_t(AscendC::GetSystemCycle());}
    template<AscendC::HardEvent E> __aicore__ inline void Observe(uint32_t field){
        if(!active)return;
        auto id=GetTPipePtr()->AllocEventID<E>();
        AscendC::SetFlag<E>(id);AscendC::WaitFlag<E>(id);Mark(field);
        GetTPipePtr()->ReleaseEventID<E>(id);
    }
    __aicore__ inline void Store(){
        if(!active)return;
        for(uint32_t i=0;i<48;++i)AscendC::WriteGmBypassDCache<uint32_t>(
            reinterpret_cast<__gm__ uint32_t *>(target+(i/8)*128+(i%8)*4),data[i]);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
};
#if defined(__DAV_C220_VEC__)
__aicore__ inline void PoolBeginSupply(SupplyTrace &trace,GM_ADDR tail,uint32_t group,
    uint32_t lane,uint32_t n,uint32_t count,uint32_t head,uint32_t chunk) {
    trace.sample=PoolTraceSample(n,count);trace.active=trace.sample<8;if(!trace.active)return;
    for(uint32_t i=0;i<32;++i)trace.data[i]=0;
    trace.data[0]=0x53555051;trace.data[2]=head;trace.data[3]=chunk;
    trace.data[4]=group;trace.data[5]=lane;trace.data[28]=n;trace.data[29]=count;
    trace.target=tail+((group*3+lane+1)*8+trace.sample)*1024;
    trace.vecDone=GetTPipePtr()->AllocEventID<AscendC::HardEvent::V_S>();
}
#elif defined(__DAV_C220_CUBE__)
class PoolObservedSlots:public ConsumerL0Slots {
    PoolLocalTrace *trace_{};AscendC::TEventID m_[4]{},f_[5]{};uint32_t pm_=0,pf_=0;
    __aicore__ inline void QueueM(uint32_t i){if(trace_ && trace_->active){AscendC::SetFlag<AscendC::HardEvent::M_S>(m_[i]);pm_|=1U<<i;}}
    __aicore__ inline void QueueF(uint32_t i){if(trace_ && trace_->active){AscendC::SetFlag<AscendC::HardEvent::FIX_S>(f_[i]);pf_|=1U<<i;}}
    __aicore__ inline void M(uint32_t i,uint32_t field){if(pm_&(1U<<i)){AscendC::WaitFlag<AscendC::HardEvent::M_S>(m_[i]);trace_->Mark(field);pm_&=~(1U<<i);}}
    __aicore__ inline void F(uint32_t i,uint32_t field){if(pf_&(1U<<i)){AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(f_[i]);trace_->Mark(field);pf_&=~(1U<<i);}}
public:
    __aicore__ inline void Init(AscendC::LocalTensor<bfloat16_t>a,AscendC::LocalTensor<bfloat16_t>b,AscendC::LocalTensor<float>c){
        ConsumerL0Slots::Init(a,b,c);
        for(uint32_t i=0;i<4;++i)m_[i]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::M_S>();
        for(uint32_t i=0;i<5;++i)f_[i]=GetTPipePtr()->AllocEventID<AscendC::HardEvent::FIX_S>();
    }
    __aicore__ inline void BeginTrace(PoolLocalTrace &trace){trace_=&trace;}
    template<uint32_t N,bool O,typename T> __aicore__ inline void IssueD(AscendC::GlobalTensor<T> out){
        if(trace_)trace_->Mark(5);ConsumerL0Slots::IssueD<N,O>(out);QueueM(0);QueueF(0);if(trace_)trace_->Mark(6);
    }
    template<uint32_t N> __aicore__ inline void IssueE(AscendC::LocalTensor<bfloat16_t> q,uint32_t bank){
        ConsumerL0Slots::IssueE<N>(q,bank);QueueM(1);if(trace_)trace_->Mark(7);
    }
    __aicore__ inline void ObserveDE(){M(0,8);F(0,9);M(1,10);}
    template<uint32_t N,bool B> __aicore__ inline void IssueY(AscendC::LocalTensor<bfloat16_t> y){
        if(trace_)trace_->Mark(16);ConsumerL0Slots::IssueY<N,B>(y);QueueM(2);QueueF(1);
        M(2,17);F(1,18); // mandatory Y write precedes any L1 Y read
    }
    template<uint32_t N,typename T> __aicore__ inline void IssueDelta(AscendC::LocalTensor<bfloat16_t> y,AscendC::GlobalTensor<T> out,uint32_t bank){
        if(trace_)trace_->Mark(19);ConsumerL0Slots::IssueDelta<N>(y,out,bank);QueueM(3);QueueF(2);
    }
    template<uint32_t N> __aicore__ inline void IssueOutput(AscendC::LocalTensor<bfloat16_t> a,AscendC::GlobalTensor<bfloat16_t>out,uint32_t stride,uint32_t bank,uint32_t chunk=0){
        if(trace_){trace_->Mark(22);if(trace_->active){trace_->data[8+29]=chunk;trace_->data[8+30]=bank;}}
        ConsumerL0Slots::IssueOutput<N>(a,out,stride,bank,chunk);QueueF(3+bank);
    }
    __aicore__ inline void ObserveDeltaOutput(){M(3,20);F(2,21);F(3,23);F(4,31);}
    __aicore__ inline void Release(){
        for(uint32_t i=0;i<4;++i)GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::M_S>(m_[i]);
        for(uint32_t i=0;i<5;++i)GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::FIX_S>(f_[i]);
        ConsumerL0Slots::Release();
    }
};
#endif
}
#define POOL_MARK(n) pt.Mark(n)
#define POOL_OBSERVE(E,n) pt.Observe<AscendC::HardEvent::E>(n)
#else
#define POOL_MARK(n) ((void)0)
#define POOL_OBSERVE(E,n) ((void)0)
#endif
