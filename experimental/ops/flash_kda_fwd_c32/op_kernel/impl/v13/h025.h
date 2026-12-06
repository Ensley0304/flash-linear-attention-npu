// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "kernel_operator.h"
#include "h024.h"

namespace FLC32V13_KdaForward::FLC32V13_Arch22::FLC32V13_Chunk32::FLC32V13_NativeTail {
template<class L> struct Memory {
    __aicore__ static inline uint32_t Begin(GM_ADDR config,uint32_t seq) {
        return uint32_t(reinterpret_cast<const __gm__ uint64_t*>(config)[6+seq]);
    }
    __aicore__ static inline uint32_t End(GM_ADDR config,uint32_t seq) {
        return uint32_t(reinterpret_cast<const __gm__ uint64_t*>(config)[7+seq]);
    }
    __aicore__ static inline uint32_t Chunks(GM_ADDR config,uint32_t seq) {
        const uint32_t n=End(config,seq)-Begin(config,seq);return n/32+(n%32!=0);
    }
    __aicore__ static inline uint32_t Rows(GM_ADDR config,uint32_t seq) {return (End(config,seq)-Begin(config,seq))%32;}
    __aicore__ static inline bool Partial(GM_ADDR config,uint32_t seq,uint32_t local) {return Rows(config,seq)!=0 && local+1==Chunks(config,seq);}
    __aicore__ static inline uint32_t Token(GM_ADDR config,uint32_t seq,uint32_t local) {return Partial(config,seq,local)?0:Begin(config,seq)+32*local;}
    __aicore__ static inline uint32_t OutputToken(GM_ADDR config,uint32_t seq,uint32_t local) {return Partial(config,seq,local)?0:Begin(config,seq)+32*local;}
    __aicore__ static inline uint32_t VirtualCut(GM_ADDR config,uint32_t seq) {
        uint32_t n=0;for(uint32_t s=0;s<seq;++s)n+=Chunks(config,s);return n;
    }
    template<class T> __aicore__ static inline void Input(AscendC::GlobalTensor<T>& tensor,
        GM_ADDR workspace,GM_ADDR config,uint32_t seq,uint32_t local,uint64_t field) {
        if(Partial(config,seq,local)) tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace+L::Sequence(seq)+field));
    }
    template<class T> __aicore__ static inline void Output(AscendC::GlobalTensor<T>& tensor,
        GM_ADDR workspace,GM_ADDR config,uint32_t seq,uint32_t local) {
        if(Partial(config,seq,local)) tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace+L::Sequence(seq)+L::Output));
    }
#if defined(__DAV_C220_VEC__)
    template<class T> __aicore__ static inline void PackField(AscendC::LocalTensor<T> tile,
        GM_ADDR input,GM_ADDR output,uint32_t start,uint32_t head,uint32_t rows) {
        AscendC::Duplicate(tile,static_cast<T>(0),32*128);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::GlobalTensor<T> source,target;source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input));target.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        constexpr uint16_t blocks=128*sizeof(T)/32;
        // Every q/k/v/g row is 256/512 bytes, even at an arbitrary seq start.
        AscendC::DataCopyParams in{uint16_t(rows),blocks,uint16_t((L::H-1)*blocks),0};
        AscendC::DataCopy(tile,source[(uint64_t(start)*L::H+head)*128],in);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::DataCopyParams out{32,blocks,0,uint16_t((L::H-1)*blocks)};
        AscendC::DataCopy(target[head*128],tile,out);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
    __aicore__ static inline void Pack(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
        GM_ADDR workspace,GM_ADDR config,uint32_t worker) {
        if(worker>=L::H*L::S)return;
        const uint32_t seq=worker/L::H,head=worker%L::H,rows=Rows(config,seq);
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*1024);
        if(rows) {
            const uint32_t start=End(config,seq)-rows;const auto base=workspace+L::Sequence(seq);
            auto bf=ub.Get<bfloat16_t>();auto fp=ub.Get<float>();
            PackField(bf,q,base+L::Q,start,head,rows);PackField(bf,k,base+L::K,start,head,rows);
            PackField(bf,v,base+L::V,start,head,rows);PackField(fp,g,base+L::G,start,head,rows);
            if(head==0) {
                AscendC::Duplicate(fp,0.0F,32*L::H);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::GlobalTensor<float> source,target;source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+L::Beta));
                AscendC::DataCopyExtParams cp{1,uint32_t(rows*L::H*sizeof(float)),0,0,0};
                AscendC::DataCopyPadExtParams<float> pad{true,0,uint8_t((8-(rows*L::H)%8)%8),0.0F};
                AscendC::DataCopyPad(fp,source[uint64_t(start)*L::H],cp,pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                AscendC::DataCopy(target,fp,32*L::H);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            }
        }
        // No mutable GM control metadata: every core derives virtual cuts
        // from the immutable SDK tiling. Only raw tail data crosses this barrier.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ static inline void Finish(GM_ADDR workspace,GM_ADDR output,GM_ADDR config,uint32_t worker) {
        if(worker>=L::H*L::S)return;
        const uint32_t seq=worker/L::H,head=worker%L::H,rows=Rows(config,seq);if(!rows)return;
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,8*1024);auto tile=ub.Get<bfloat16_t>();
        AscendC::GlobalTensor<bfloat16_t> source,target;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+L::Sequence(seq)+L::Output));target.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
        AscendC::DataCopyParams in{uint16_t(rows),8,uint16_t((L::H-1)*8),0};AscendC::DataCopy(tile,source[head*128],in);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::DataCopyParams out{uint16_t(rows),8,0,uint16_t((L::H-1)*8)};
        AscendC::DataCopy(target[(uint64_t(End(config,seq)-rows)*L::H+head)*128],tile,out);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif
};
} // namespace FLC32V13_KdaForward::FLC32V13_Arch22::FLC32V13_Chunk32::FLC32V13_NativeTail
