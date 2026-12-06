// Private sparse diagnostic; independent GM, no tensor scratch/UB alias.
// At sampled S7 points the caller reuses MTE3_S event 0 for completion.
#pragma once
#if defined(FLC32V03_KDA_REPLAY_SPARSE_TRACE)
namespace FLC32V03_KdaForward::FLC32V03_Arch22::FLC32V03_Chunk32 {
struct ReplayTrace {
    uint32_t ticks[32]{};
    uint32_t sample;
    __aicore__ inline ReplayTrace(uint32_t chunk) : sample(
#if defined(FLC32V03_KDA_FIXED_PREPARE_TRACE)
        chunk==8 ? 0U : chunk==9 ? 1U : chunk==128 ? 2U : chunk==129 ? 3U : 5U) {}
#elif defined(FLC32V03_KDA_FIXED_LAG_TRACE)
        chunk>=8 && chunk<12 ? chunk-8 : 5U) {}
#else
        chunk==8 ? 0U : chunk==128 ? 1U : chunk==512 ? 2U : chunk==2048 ? 3U : 5U) {}
#endif
    __aicore__ inline void Mark(uint32_t field) {
        if(sample<5) ticks[4+field]=uint32_t(AscendC::GetSystemCycle());
    }
    __aicore__ inline void Store(GM_ADDR tail,uint32_t heads,uint32_t blocks,uint32_t seq,
        uint32_t group,uint32_t lane,uint32_t head,uint32_t chunk) {
        if(sample>=5) return;
        ticks[0]=0x52504c59; ticks[1]=seq; ticks[2]=head; ticks[3]=chunk;
        const uint64_t record=(((uint64_t(seq)*heads+head)*blocks+group)*3+lane)*5+sample;
        for(uint32_t i=0;i<32;++i) {
            // DAV2201 bypass writes may only use the first 32 B per 128 B.
            auto dst=reinterpret_cast<__gm__ uint32_t *>(tail+record*1024+
                (i/8)*128+(i%8)*4);
            AscendC::WriteGmBypassDCache<uint32_t>(dst,ticks[i]);
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
};
} // namespace FLC32V03_KdaForward::FLC32V03_Arch22::FLC32V03_Chunk32
#define FLC32V03_REPLAY_MARK(n) replayTrace.Mark(n)
#else
#define FLC32V03_REPLAY_MARK(n) ((void)0)
#endif
