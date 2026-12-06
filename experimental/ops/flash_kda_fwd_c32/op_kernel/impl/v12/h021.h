// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "h017.h"
#include "h032.h"
#include "h004.h"
#ifndef FLC32V12_KDA_C32_NEXT_INPUT_POLICY
#define FLC32V12_KDA_C32_NEXT_INPUT_POLICY 0
#endif
#ifndef FLC32V12_KDA_C32_Y_FULL_FIX
#define FLC32V12_KDA_C32_Y_FULL_FIX false
#endif
static_assert(FLC32V12_KDA_C32_NEXT_INPUT_POLICY>=0 && FLC32V12_KDA_C32_NEXT_INPUT_POLICY<=2);
#if defined(FLC32V12_KDA_G5_TRACE)
#include "h007.h"
#endif

namespace FLC32V12_KdaForward::FLC32V12_Arch22::FLC32V12_Chunk32 {
// Independent operand slots; no double-head scheduling or Delta double buffer.
constexpr uint32_t SlotsL0ABytes=26*KiB, SlotsL0BBytes=56*KiB;
class ConsumerL0Slots {
    enum ASlot:uint32_t { AD=0,AE=1,AK=2,ASmall=3 };
    enum CSlot:uint32_t { CD=0,CY=1,CDelta=2,CE0=3,CE1=4 };
    AscendC::LocalTensor<bfloat16_t> a_,b_;
    AscendC::LocalTensor<float> c_;
    AscendC::TEventID aFree_[4]{},ready_[5]{},cFree_[5]{},result_[5]{};
    AscendC::TEventID stateFree_{},gmReady_{},yRead_{},yWrite_{};
    bool cachedD_=false;
    bool cachedE_=false,cachedK_=false;
#if defined(FLC32V12_KDA_G5_TRACE)
    G5Trace g5_;bool g5Future_=false,g5Token_=false;
    uint32_t g5Cached_[3]{0xffffffffU,0xffffffffU,0xffffffffU};
    AscendC::TEventID g5Copy_{},g5State_{};
    __aicore__ inline void G5Load(uint32_t slot) {
        if(g5Future_) {g5_.Mark(49+slot);g5_.Add(46+slot);g5Cached_[slot]=g5_.Chunk()+1;}
        else {g5_.Mark(17+slot*8);g5_.Add(22+slot*8);}
    }
#endif
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
    uint32_t trace_[64]{},traceSample_=5,traceO_=0;
    bool traceNext_=false;
    AscendC::TEventID traceM_[2]{},traceFix_[5]{},traceCopy_{},traceScalar_{};
    __aicore__ inline void Mark(uint32_t field) {
        if(traceSample_<4) trace_[field]=uint32_t(AscendC::GetSystemCycle());
    }
#endif
    template<AscendC::HardEvent E> __aicore__ inline void Set(AscendC::TEventID id) {
        AscendC::SetFlag<E>(static_cast<event_t>(id));
    }
    template<AscendC::HardEvent E> __aicore__ inline void Wait(AscendC::TEventID id) {
        AscendC::WaitFlag<E>(static_cast<event_t>(id));
    }
    __aicore__ inline void InputReady(uint32_t slot) {
#if defined(FLC32V12_KDA_G5_TRACE)
        if(slot<3) {g5_.Mark(18+slot*8);g5_.Add(56+slot);}
#endif
        Set<AscendC::HardEvent::MTE1_M>(ready_[slot]);
    }
    __aicore__ inline void Consume(uint32_t slot) {
#if defined(FLC32V12_KDA_G5_TRACE)
        if(slot<3) {g5_.Mark(19+slot*8);g5_.Add(56+slot,1U<<8);}
#endif
        Wait<AscendC::HardEvent::MTE1_M>(ready_[slot]);
    }
    __aicore__ inline void AcquireA(uint32_t slot) {
#if defined(FLC32V12_KDA_G5_TRACE)
        if(slot<3)g5_.Mark(g5Future_ ? 8+slot : 16+slot*8);
#endif
        Wait<AscendC::HardEvent::M_MTE1>(aFree_[slot]);
    }
    __aicore__ inline void ReleaseA(uint32_t slot) {
#if defined(FLC32V12_KDA_G5_TRACE)
        if(slot<3) {g5_.Mark(20+slot*8);g5_.Add(56+slot,1U<<16);}
#endif
        Set<AscendC::HardEvent::M_MTE1>(aFree_[slot]);
    }
    __aicore__ inline void AcquireC(uint32_t slot) {
        Wait<AscendC::HardEvent::FIX_M>(cFree_[slot]);
    }
    __aicore__ inline void ResultReady(uint32_t slot) {
        Set<AscendC::HardEvent::M_FIX>(result_[slot]);
        Wait<AscendC::HardEvent::M_FIX>(result_[slot]);
    }
    __aicore__ inline void ReleaseC(uint32_t slot) {
        Set<AscendC::HardEvent::FIX_M>(cFree_[slot]);
    }
    __aicore__ inline void RetireUnusedCache(uint32_t slot,bool& cached) {
        if(cached) {
            // LOAD may still be in flight: retire through M, then return
            // the free token. Do not manufacture a free before its last write.
            InputReady(slot);Consume(slot);ReleaseA(slot);cached=false;
        }
    }
public:
    __aicore__ inline void Init(AscendC::LocalTensor<bfloat16_t> a,
        AscendC::LocalTensor<bfloat16_t> b,AscendC::LocalTensor<float> c) {
        a_=a;b_=b;c_=c;
        auto *p=GetTPipePtr();
        for(uint32_t i=0;i<4;++i) aFree_[i]=p->AllocEventID<AscendC::HardEvent::M_MTE1>();
        stateFree_=p->AllocEventID<AscendC::HardEvent::M_MTE1>();
        for(uint32_t i=0;i<5;++i) {
            ready_[i]=p->AllocEventID<AscendC::HardEvent::MTE1_M>();
            cFree_[i]=p->AllocEventID<AscendC::HardEvent::FIX_M>();
            result_[i]=p->AllocEventID<AscendC::HardEvent::M_FIX>();
        }
        gmReady_=p->AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
        yRead_=p->AllocEventID<AscendC::HardEvent::FIX_MTE1>();
        yWrite_=p->AllocEventID<AscendC::HardEvent::FIX_MTE2>();
#if defined(FLC32V12_KDA_G5_TRACE)
        g5Copy_=p->AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
        g5State_=p->AllocEventID<AscendC::HardEvent::MTE2_S>();
#endif
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        for(uint32_t i=0;i<2;++i) traceM_[i]=p->AllocEventID<AscendC::HardEvent::M_S>();
        for(uint32_t i=0;i<5;++i) traceFix_[i]=p->AllocEventID<AscendC::HardEvent::FIX_S>();
        traceCopy_=p->AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
        traceScalar_=p->AllocEventID<AscendC::HardEvent::MTE2_S>();
#endif
    }
    __aicore__ inline void BeginTask() {
        cachedD_=false;
        cachedE_=false;cachedK_=false;
#if defined(FLC32V12_KDA_G5_TRACE)
        for(uint32_t i=0;i<3;++i)g5Cached_[i]=0xffffffffU;
#endif
        for(uint32_t i=0;i<4;++i) ReleaseA(i);
        Set<AscendC::HardEvent::M_MTE1>(stateFree_);
        for(uint32_t i=0;i<5;++i) ReleaseC(i);
    }
    __aicore__ inline void EndTask() {
        if constexpr (FLC32V12_KDA_C32_NEXT_INPUT_POLICY!=0) {
            RetireUnusedCache(AD,cachedD_);
            RetireUnusedCache(AE,cachedE_);
            RetireUnusedCache(AK,cachedK_);
        }
        for(uint32_t i=0;i<4;++i) AcquireA(i);
        Wait<AscendC::HardEvent::M_MTE1>(stateFree_);
        for(uint32_t i=0;i<5;++i) AcquireC(i);
        AscendC::PipeBarrier<PIPE_ALL>(); // Only task boundary, all outputs drained.
    }
    __aicore__ inline void Release() {
        auto *p=GetTPipePtr();
        for(uint32_t i=0;i<4;++i) p->ReleaseEventID<AscendC::HardEvent::M_MTE1>(aFree_[i]);
        p->ReleaseEventID<AscendC::HardEvent::M_MTE1>(stateFree_);
        for(uint32_t i=0;i<5;++i) {
            p->ReleaseEventID<AscendC::HardEvent::MTE1_M>(ready_[i]);
            p->ReleaseEventID<AscendC::HardEvent::FIX_M>(cFree_[i]);
            p->ReleaseEventID<AscendC::HardEvent::M_FIX>(result_[i]);
        }
        p->ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(gmReady_);
        p->ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(yRead_);
        p->ReleaseEventID<AscendC::HardEvent::FIX_MTE2>(yWrite_);
#if defined(FLC32V12_KDA_G5_TRACE)
        p->ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(g5Copy_);
        p->ReleaseEventID<AscendC::HardEvent::MTE2_S>(g5State_);
#endif
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        for(uint32_t i=0;i<2;++i) p->ReleaseEventID<AscendC::HardEvent::M_S>(traceM_[i]);
        for(uint32_t i=0;i<5;++i) p->ReleaseEventID<AscendC::HardEvent::FIX_S>(traceFix_[i]);
        p->ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(traceCopy_);
        p->ReleaseEventID<AscendC::HardEvent::MTE2_S>(traceScalar_);
#endif
    }
#if defined(FLC32V12_KDA_G5_TRACE)
    __aicore__ inline void G5Begin(uint32_t seq,uint32_t head,uint32_t group,uint32_t chunk,uint32_t chunks) {
        g5_.Begin(seq,head,group,0,chunk,chunks);g5Future_=false;
        g5_.Set(11,uint32_t(cachedD_)|(uint32_t(cachedE_)<<1)|(uint32_t(cachedK_)<<2));
        for(uint32_t i=0;i<3;++i)g5_.Set(21+i*8,g5Cached_[i]);
    }
    __aicore__ inline void G5StateIssue() {g5_.Mark(40);}
    __aicore__ inline void G5Finish(GM_ADDR tail,uint32_t heads,uint32_t blocks) {
        if(!g5_.Active())return;
        Set<AscendC::HardEvent::MTE2_S>(g5State_);Wait<AscendC::HardEvent::MTE2_S>(g5State_);g5_.Mark(41);
        if(g5Token_) {Wait<AscendC::HardEvent::MTE1_MTE2>(g5Copy_);
            Set<AscendC::HardEvent::MTE2_S>(g5State_);Wait<AscendC::HardEvent::MTE2_S>(g5State_);
            g5Token_=false;g5_.Mark(52);}
        g5_.Set(55,uint32_t(cachedD_)|(uint32_t(cachedE_)<<1)|(uint32_t(cachedK_)<<2));
        g5_.Store(tail,heads,blocks);
    }
#endif
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
    __aicore__ inline void TraceStart(uint32_t seq,uint32_t head,uint32_t group,uint32_t chunk) {
#if defined(FLC32V12_KDA_FIXED_LAG_TRACE)
        traceSample_=chunk>=8 && chunk<12 ? chunk-8 : 5U;
#else
        traceSample_=chunk==8 ? 0U : chunk==128 ? 1U : chunk==512 ? 2U : chunk==2048 ? 3U : 5U;
#endif
        if(traceSample_>=4) return;
        for(uint32_t i=0;i<64;++i) trace_[i]=0;
        traceO_=0;traceNext_=false;
        trace_[0]=0x534c4f54;trace_[1]=seq;trace_[2]=head;trace_[3]=chunk;
        trace_[4]=group;trace_[5]=chunk&1U;
        for(uint32_t i=0;i<4;++i) trace_[40+i]=aFree_[i];
        trace_[44]=stateFree_;
        for(uint32_t i=0;i<5;++i) {trace_[45+i]=ready_[i];trace_[50+i]=cFree_[i];trace_[55+i]=result_[i];}
        trace_[60]=gmReady_;trace_[61]=yRead_;trace_[62]=yWrite_;trace_[63]=1;
    }
    __aicore__ inline void TraceObserveD() {
        if(traceSample_>=4) return;
        // Observe after E has been issued; never serialize D/E input issuance.
        Mark(32);Wait<AscendC::HardEvent::M_S>(traceM_[0]);Mark(19);
        Mark(33);Wait<AscendC::HardEvent::FIX_S>(traceFix_[0]);Mark(20);
        Wait<AscendC::HardEvent::MTE2_S>(traceScalar_);Mark(25);
    }
    __aicore__ inline void TraceFinishIssued() {
        if(traceSample_>=4) return;
        Mark(36);Wait<AscendC::HardEvent::M_S>(traceM_[1]);Mark(22);
        Mark(37);Wait<AscendC::HardEvent::FIX_S>(traceFix_[2]);Mark(23);
        for(uint32_t bank=0;bank<2;++bank) if(traceO_&(1U<<bank)) {
            Mark(38+bank);Wait<AscendC::HardEvent::FIX_S>(traceFix_[3+bank]);Mark(24);
        }
        if(traceNext_) {Wait<AscendC::HardEvent::MTE2_S>(traceScalar_);Mark(26);}
    }
    __aicore__ inline void TraceObserveCorrReady() {
        if(traceSample_>=4) return;
        // TraceObserveD consumed the earlier Kres token. This fresh token
        // observes the queued VecReady1 MTE2 wait, not merely its issue.
        Set<AscendC::HardEvent::MTE2_S>(traceScalar_);
        Wait<AscendC::HardEvent::MTE2_S>(traceScalar_);
    }
    __aicore__ inline void TraceObserveState() {
        if(traceSample_>=4) return;
        Mark(35);Set<AscendC::HardEvent::MTE2_S>(traceScalar_);
        Wait<AscendC::HardEvent::MTE2_S>(traceScalar_);Mark(31);
    }
    __aicore__ inline void TraceStore(GM_ADDR tail,uint32_t heads,uint32_t blocks) {
        if(traceSample_>=4) return;
        const uint64_t record=(((uint64_t(trace_[1])*heads+trace_[2])*blocks+trace_[4])*3)*5+traceSample_;
        for(uint32_t i=0;i<64;++i) {
            auto ptr=reinterpret_cast<__gm__ uint32_t *>(tail+record*1024+(i/8)*128+(i%8)*4);
            AscendC::WriteGmBypassDCache<uint32_t>(ptr,trace_[i]);
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
#endif
    __aicore__ inline void GmToL1Ready() {
        Set<AscendC::HardEvent::MTE2_MTE1>(gmReady_);
        Wait<AscendC::HardEvent::MTE2_MTE1>(gmReady_);
    }
    template<uint32_t N> __aicore__ inline void LoadD(
        AscendC::LocalTensor<bfloat16_t> kp,AscendC::LocalTensor<bfloat16_t> state) {
        GmToL1Ready();
        if(!cachedD_) {AcquireA(AD);
#if defined(FLC32V12_KDA_G5_TRACE)
            G5Load(AD);
#endif
            BulkLeft<Chunk,KeyDim>(a_,kp);}
        cachedD_=false;
        Wait<AscendC::HardEvent::M_MTE1>(stateFree_);
#if defined(FLC32V12_KDA_G5_TRACE)
        g5_.Mark(42);
#endif
        BulkRight<KeyDim,N>(b_,state);
        InputReady(AD);
    }
    template<uint32_t N,bool Output,typename DType=float> __aicore__ inline void IssueD(AscendC::GlobalTensor<DType> out) {
        Consume(AD);AcquireC(CD);
        AscendC::MmadParams mm{};mm.m=Chunk;mm.n=N;mm.k=KeyDim;mm.cmatrixInitVal=true;
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        Mark(8);if(traceSample_<4) trace_[30]=N|(Output ? 0x1000U : 0U);
#endif
        AscendC::Mmad(c_[Short0L0C/4],a_,b_,mm);
#if defined(FLC32V12_KDA_G5_TRACE)
        g5_.Mark(43);
#endif
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        if(traceSample_<4) Set<AscendC::HardEvent::M_S>(traceM_[0]);
#endif
        ReleaseA(AD);
        if constexpr (!Output) Set<AscendC::HardEvent::M_MTE1>(stateFree_);
        ResultReady(CD);
        auto store=AscendC::FixpipeParamsV220(N,Chunk,Chunk,N,false);
        store.quantPre=sizeof(DType)==2 ? QuantMode_t::F322BF16 : QuantMode_t::NoQuant;
        AscendC::Fixpipe<DType,float,ProjectNdOutput>(out,c_[Short0L0C/4],store);
        ReleaseC(CD);
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        if(traceSample_<4) Set<AscendC::HardEvent::FIX_S>(traceFix_[0]);
#endif
    }
    __aicore__ inline void PreloadKres(AscendC::LocalTensor<bfloat16_t> k) {
        if constexpr(FLC32V12_KDA_C32_NEXT_INPUT_POLICY==2) {
            if(!cachedK_) {AcquireA(AK);
#if defined(FLC32V12_KDA_G5_TRACE)
                G5Load(AK);
#endif
                BulkDeltaLeft(a_[16*KiB/2],k);}
            cachedK_=false;
        } else {AcquireA(AK);
#if defined(FLC32V12_KDA_G5_TRACE)
            G5Load(AK);
#endif
            BulkDeltaLeft(a_[16*KiB/2],k);}
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        Mark(9);
#endif
        InputReady(AK);
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        if(traceSample_<4) {
            Set<AscendC::HardEvent::MTE1_MTE2>(traceCopy_);Wait<AscendC::HardEvent::MTE1_MTE2>(traceCopy_);
            Set<AscendC::HardEvent::MTE2_S>(traceScalar_);
        }
#endif
    }
    template<uint32_t N> __aicore__ inline void IssueE(
        AscendC::LocalTensor<bfloat16_t> qp,uint32_t bank) {
        if constexpr(FLC32V12_KDA_C32_NEXT_INPUT_POLICY!=0) {
            if(!cachedE_) {AcquireA(AE);
#if defined(FLC32V12_KDA_G5_TRACE)
                G5Load(AE);
#endif
                BulkLeft<Chunk,KeyDim>(a_[8*KiB/2],qp);}
            cachedE_=false;
        } else {AcquireA(AE);
#if defined(FLC32V12_KDA_G5_TRACE)
            G5Load(AE);
#endif
            BulkLeft<Chunk,KeyDim>(a_[8*KiB/2],qp);}
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        Mark(10);
#endif
        InputReady(AE);
        Consume(AE);AcquireC(CE0+bank);
        AscendC::MmadParams mm{};mm.m=Chunk;mm.n=N;mm.k=KeyDim;mm.cmatrixInitVal=true;
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        Mark(11);
#endif
        AscendC::Mmad(c_[bank*16*KiB/4],a_[8*KiB/2],b_,mm);
#if defined(FLC32V12_KDA_G5_TRACE)
        g5_.Mark(44);
#endif
        ReleaseA(AE);Set<AscendC::HardEvent::M_MTE1>(stateFree_);
    }
    template<uint32_t N> __aicore__ inline void LoadY(
        AscendC::LocalTensor<bfloat16_t> m,AscendC::LocalTensor<bfloat16_t> corr) {
        GmToL1Ready();AcquireA(ASmall);
        BulkLeft<Chunk,Chunk>(a_[24*KiB/2],m);
        BulkRight<Chunk,N>(b_[32*KiB/2],corr);InputReady(ASmall);
    }
    template<uint32_t N,bool ColumnBand> __aicore__ inline void IssueY(
        AscendC::LocalTensor<bfloat16_t> y) {
        Consume(ASmall);AcquireC(CY);
        AscendC::MmadParams mm{};mm.m=Chunk;mm.n=N;mm.k=Chunk;mm.cmatrixInitVal=true;
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        Mark(12);
#endif
        AscendC::Mmad(c_[Short1L0C/4],a_[24*KiB/2],b_[32*KiB/2],mm);
        ReleaseA(ASmall);ResultReady(CY);
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        Mark(13);
#endif
        if constexpr(FLC32V12_KDA_C32_Y_FULL_FIX) {
            auto p=AscendC::FixpipeParamsV220(N,Chunk,Chunk,Chunk,false);
            p.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(y,c_[Short1L0C/4],p);
        } else for(uint32_t col=0;col<N/16;++col) {
            if constexpr (ColumnBand) {
                auto p=AscendC::FixpipeParamsV220(16,Chunk,Chunk,Chunk,false);
                p.quantPre=QuantMode_t::F322BF16;const uint32_t off=col*Chunk*16;
                AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(y[off],c_[Short1L0C/4+off],p);
            } else {
                for(uint32_t row=0;row<Chunk/16;++row) {
                    auto p=AscendC::FixpipeParamsV220(16,16,16,Chunk,false);
                    p.quantPre=QuantMode_t::F322BF16;const uint32_t off=col*Chunk*16+row*256;
                    AscendC::Fixpipe<bfloat16_t,float,YNzOutput>(y[off],c_[Short1L0C/4+off],p);
                }
            }
        }
        ReleaseC(CY);
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        if(traceSample_<4) Set<AscendC::HardEvent::FIX_S>(traceFix_[1]);
#endif
        // Global L1 exclusion: no following L1 read/write passes unfinished Y.
        // Kres is already in a distinct L0A slot; never read it during this FIX.
        Set<AscendC::HardEvent::FIX_MTE1>(yRead_);Wait<AscendC::HardEvent::FIX_MTE1>(yRead_);
        Set<AscendC::HardEvent::FIX_MTE2>(yWrite_);Wait<AscendC::HardEvent::FIX_MTE2>(yWrite_);
    }
    template<uint32_t N,typename DeltaType=float> __aicore__ inline void IssueDelta(
        AscendC::LocalTensor<bfloat16_t> y,AscendC::GlobalTensor<DeltaType> out,uint32_t bank) {
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        if(traceSample_<4) {Mark(34);Wait<AscendC::HardEvent::FIX_S>(traceFix_[1]);Mark(21);}
#endif
        auto by=b_[(40+bank*8)*KiB/2];
        BulkRight<Chunk,N>(by,y);InputReady(4);
        Consume(AK);Consume(4);AcquireC(CDelta);
        AscendC::MmadParams mm{};mm.m=KeyDim;mm.n=N;mm.k=Chunk;mm.cmatrixInitVal=true;
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        Mark(14);
#endif
        AscendC::Mmad(c_[DeltaL0C/4],a_[16*KiB/2],by,mm);
#if defined(FLC32V12_KDA_G5_TRACE)
        g5_.Mark(45);
#endif
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        if(traceSample_<4) Set<AscendC::HardEvent::M_S>(traceM_[1]);
#endif
        ReleaseA(AK);ResultReady(CDelta);
        auto store=AscendC::FixpipeParamsV220(N,KeyDim,KeyDim,N,false);
        store.quantPre=sizeof(DeltaType)==2 ? QuantMode_t::F322BF16 : QuantMode_t::NoQuant;
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        Mark(15);
#endif
        AscendC::Fixpipe<DeltaType,float,DeltaNdOutput>(out,c_[DeltaL0C/4],store);
        ReleaseC(CDelta);
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        if(traceSample_<4) Set<AscendC::HardEvent::FIX_S>(traceFix_[2]);
#endif
    }
    template<uint32_t N> __aicore__ inline void IssueOutput(
        AscendC::LocalTensor<bfloat16_t> a,AscendC::GlobalTensor<bfloat16_t> out,
        uint32_t rowStride,uint32_t bank,uint32_t outputChunk=0) {
        AcquireA(ASmall);BulkLeft<Chunk,Chunk>(a_[24*KiB/2],a);InputReady(ASmall);
        Consume(ASmall);
        AscendC::MmadParams mm{};mm.m=Chunk;mm.n=N;mm.k=Chunk;mm.cmatrixInitVal=false;
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        if(traceSample_<4 && trace_[16]!=0) {trace_[6]=trace_[16];trace_[7]=trace_[17];}
        Mark(16);if(traceSample_<4) {trace_[27]=outputChunk;trace_[28]=bank;}
#endif
        AscendC::Mmad(c_[bank*16*KiB/4],a_[24*KiB/2],b_[(40+bank*8)*KiB/2],mm);
        ReleaseA(ASmall);ResultReady(CE0+bank);
        auto store=AscendC::FixpipeParamsV220(N,Chunk,Chunk,rowStride,false);
        store.quantPre=QuantMode_t::F322BF16;
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        Mark(17);
#endif
        AscendC::Fixpipe<bfloat16_t,float,ProjectNdOutput>(out,c_[bank*16*KiB/4],store);
        ReleaseC(CE0+bank);
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        if(traceSample_<4) {Set<AscendC::HardEvent::FIX_S>(traceFix_[3+bank]);traceO_|=1U<<bank;}
#endif
    }
    __aicore__ inline void PreloadNextKplus(AscendC::LocalTensor<bfloat16_t> kp) {
        GmToL1Ready();AcquireA(AD);
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        Mark(18);if(traceSample_<4) {traceNext_=true;trace_[29]=trace_[3]+1;}
#endif
#if defined(FLC32V12_KDA_G5_TRACE)
        G5Load(AD);
#endif
        BulkLeft<Chunk,KeyDim>(a_,kp);cachedD_=true;
#if defined(FLC32V12_KDA_SLOT_SPARSE_TRACE)
        if(traceSample_<4) {
            Set<AscendC::HardEvent::MTE1_MTE2>(traceCopy_);Wait<AscendC::HardEvent::MTE1_MTE2>(traceCopy_);
            Set<AscendC::HardEvent::MTE2_S>(traceScalar_);
        }
#endif
    }
    template<bool Output> __aicore__ inline void PreloadNextInputs(
        AscendC::LocalTensor<bfloat16_t> kp,AscendC::LocalTensor<bfloat16_t> qp,
        AscendC::LocalTensor<bfloat16_t> kr) {
        // AD owns the existing acquire/load/fence. AE/AK have independent
        // physical ranges and free channels; ready is deferred to real use.
#if defined(FLC32V12_KDA_G5_TRACE)
        g5Future_=true;
#endif
        PreloadNextKplus(kp);
        if constexpr(FLC32V12_KDA_C32_NEXT_INPUT_POLICY!=0 && Output) {
            AcquireA(AE);
#if defined(FLC32V12_KDA_G5_TRACE)
            G5Load(AE);
#endif
            BulkLeft<Chunk,KeyDim>(a_[8*KiB/2],qp);cachedE_=true;
        }
        if constexpr(FLC32V12_KDA_C32_NEXT_INPUT_POLICY==2) {
            AcquireA(AK);
#if defined(FLC32V12_KDA_G5_TRACE)
            G5Load(AK);
#endif
            BulkDeltaLeft(a_[16*KiB/2],kr);cachedK_=true;
        }
#if defined(FLC32V12_KDA_G5_TRACE)
        g5Future_=false;
        if(g5_.Active()) {Set<AscendC::HardEvent::MTE1_MTE2>(g5Copy_);g5Token_=true;}
#endif
    }
};
static_assert(SlotsL0ABytes<=64*KiB && SlotsL0BBytes<=64*KiB);
} // namespace FLC32V12_KdaForward::FLC32V12_Arch22::FLC32V12_Chunk32
