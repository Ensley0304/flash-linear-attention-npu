#pragma once
// Diagnostic only. Per-actor clock; no timestamp subtraction across lanes.
namespace FLC32V11_KdaForward::FLC32V11_Arch22::FLC32V11_Chunk32 {
constexpr uint32_t G5Samples=18;
class G5Trace {
    uint32_t words_[64]{};uint32_t sample_=G5Samples;
public:
    __aicore__ inline bool Active() const {return sample_<G5Samples;}
    __aicore__ inline void Begin(uint32_t seq,uint32_t head,uint32_t group,
        uint32_t lane,uint32_t chunk,uint32_t chunks) {
        sample_=chunk<17 ? chunk : chunk+1==chunks ? 17U : G5Samples;
        if(!Active()) {words_[5]=chunk;return;}
        for(uint32_t i=0;i<64;++i)words_[i]=0;
        words_[0]=0x47355350;words_[1]=seq;words_[2]=head;words_[3]=group;
        words_[4]=lane;words_[5]=chunk;words_[6]=chunks;words_[7]=FLC32V11_KDA_C32_NEXT_INPUT_POLICY;words_[15]=sample_;
    }
    __aicore__ inline void Set(uint32_t field,uint32_t value) {if(Active())words_[field]=value;}
    __aicore__ inline void Add(uint32_t field,uint32_t value=1) {if(Active())words_[field]+=value;}
    __aicore__ inline void Mark(uint32_t field) {Set(field,uint32_t(AscendC::GetSystemCycle()));}
    __aicore__ inline uint32_t Chunk() const {return words_[5];}
    __aicore__ inline void Store(GM_ADDR tail,uint32_t heads,uint32_t blocks) {
        if(!Active())return;
        const uint64_t row=((((uint64_t(words_[1])*heads+words_[2])*blocks+words_[3])*3+words_[4])*G5Samples+sample_);
        for(uint32_t i=0;i<64;++i) AscendC::WriteGmBypassDCache<uint32_t>(
            reinterpret_cast<__gm__ uint32_t *>(tail+row*1024+(i/8)*128+(i%8)*4),words_[i]);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
};
}
