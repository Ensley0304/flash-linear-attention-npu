#pragma once
#if defined(KDA_POOL_CAUSAL_TRACE) && defined(__DAV_C220_CUBE__)
namespace KdaForward::Arch22::Chunk32 {
__aicore__ inline void ComputePoolScoreObserved(
    AscendC::LocalTensor<bfloat16_t> l1QScore,
    AscendC::LocalTensor<bfloat16_t> l1KScorePlus,
    AscendC::LocalTensor<bfloat16_t> l1KScoreMinus,
    AscendC::LocalTensor<bfloat16_t> l0a,
    AscendC::LocalTensor<bfloat16_t> l0b,
    AscendC::LocalTensor<float> l0c,
    AscendC::GlobalTensor<float> score,PoolLocalTrace &trace)
{
    if(!trace.active){ComputeScoreTriangular32(l1QScore,l1KScorePlus,l1KScoreMinus,l0a,l0b,l0c,score);return;}
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    // The upper triangle is masked by S2 before any scalar or vector read.
    // For extreme negative gates its unused values may overflow FP32; each
    // output MAC is independent, so the finite lower triangle is unchanged.
    // One 32x32 MMAD per score removes four tiny MMAD/Fixpipe pairs and
    // repeatedly loading the same K blocks into L0A/B.
    AscendC::LoadData2DParams right{};
    right.repeatTimes = 1;
    right.srcStride = 1;
    for (uint32_t kBlock = 0; kBlock < KeyDim / 16; ++kBlock)
        for (uint32_t colBand = 0; colBand < Chunk / 16; ++colBand)
            AscendC::LoadData(
                l0b[kBlock * Chunk * 16 + colBand * 16 * 16],
                l1KScoreMinus[kBlock * Chunk * 16 + colBand * 16 * 16], right);
    for (uint32_t scoreKind = 0; scoreKind < 2; ++scoreKind) {
        auto left = scoreKind == 0 ? l1KScorePlus : l1QScore;
        for (uint32_t rowBand = 0; rowBand < Chunk / 16; ++rowBand)
            LoadScoreLeft16(l0a[rowBand * KeyDim * 16], left, rowBand);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(0);
        AscendC::MmadParams mm{};
        mm.m = Chunk;
        mm.n = Chunk;
        mm.k = KeyDim;
        mm.cmatrixInitVal = true;
        trace.Mark(scoreKind==0?5:8);
        AscendC::Mmad(l0c, l0a, l0b, mm);
        trace.Observe<AscendC::HardEvent::M_S>(scoreKind==0?6:9);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
        auto store = AscendC::FixpipeParamsV220(Chunk, Chunk, Chunk, Chunk, false);
        store.quantPre = QuantMode_t::NoQuant;
        AscendC::Fixpipe<float, float, ScoreNdOutput>(
            score[scoreKind * Chunk * Chunk], l0c, store);
        trace.Observe<AscendC::HardEvent::FIX_S>(scoreKind==0?7:10);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

}
#endif
