// Actual Y/Delta -> Vector state component; no Prepare/D/Ccorr/output branch.
#include "kernel_operator.h"
#include <type_traits>
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_slots.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_update.h"
#ifndef ENTRY
#define ENTRY gamma_bridge_probe
#endif
#ifndef PROBE_N
#define PROBE_N 128
#endif
#ifndef EARLY
#define EARLY true
#endif
#ifndef DELTA_BF
#define DELTA_BF false
#endif
using namespace KdaForward::Arch22::Chunk32;
extern "C" __global__ __aicore__ void ENTRY(GM_ADDR kr,GM_ADDR m,GM_ADDR corr,
    GM_ADDR initial,GM_ADDR gamma,GM_ADDR delta,GM_ADDR stateOutput,GM_ADDR unused0,
    GM_ADDR unused1,GM_ADDR unused2,GM_ADDR tiling,GM_ADDR unused3,GM_ADDR unused4,uint64_t syncBase) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(syncBase);
    constexpr uint32_t N=PROBE_N,count=64*N;
    using DeltaType=typename std::conditional<DELTA_BF,bfloat16_t,float>::type;
    const uint32_t steps=*reinterpret_cast<__gm__ uint64_t *>(tiling);
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<DeltaType> dg;dg.SetGlobalBuffer(reinterpret_cast<__gm__ DeltaType *>(delta));
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> la;
    AscendC::TBuf<AscendC::TPosition::B2> lb;
    AscendC::TBuf<AscendC::TPosition::CO1> lc;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(la,SlotsL0ABytes);pipe.InitBuffer(lb,SlotsL0BBytes);pipe.InitBuffer(lc,L0CBytes);
    auto nz=l1.Get<bfloat16_t>();ConsumerL0Slots slots;
    slots.Init(la.Get<bfloat16_t>(),lb.Get<bfloat16_t>(),lc.Get<float>());slots.BeginTask();
    AscendC::GlobalTensor<bfloat16_t> kg,mg,cg;
    kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kr));
    mg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(m));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(corr));
    for(uint32_t j=0;j<steps;++j) {
        LoadProjectFactor32(nz[KresL1/2],kg[j*4096]);
        LoadProjectFactor32<32>(nz[ML1/2],mg[j*1024]);
        LoadProjectFactor32<N>(nz[CcorrL1/2],cg[j*32*N]);
        slots.GmToL1Ready();slots.PreloadKres(nz[KresL1/2]);
        slots.LoadY<N>(nz[ML1/2],nz[CcorrL1/2]);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE1>(2);
        slots.IssueY<N,true>(nz[YL1/2]);
        slots.IssueDelta<N>(nz[YL1/2],dg[j*128*N],j&1U);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(3);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(0);
    }
    slots.EndTask();slots.Release();
#elif defined(__DAV_C220_VEC__)
    const uint32_t lane=AscendC::GetSubBlockIdx();
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,128*KiB);
    AscendC::GlobalTensor<bfloat16_t> init,out;
    AscendC::GlobalTensor<float> gg;
    init.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(initial));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(stateOutput));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gamma));
    auto s0=ub.GetWithOffset<bfloat16_t>(count,0);
    AscendC::DataCopy(s0,init[lane*count],count);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    for(uint32_t j=0;j<steps;++j) {
        auto current=ub.GetWithOffset<bfloat16_t>(count,(j&1U)*16*KiB);
        auto next=ub.GetWithOffset<bfloat16_t>(count,((j&1U)^1U)*16*KiB);
        auto deltaLocal=ub.GetWithOffset<float>(count,32*KiB);
        auto work=ub.GetWithOffset<float>(count,64*KiB);
        auto gammaLocal=ub.GetWithOffset<float>(64,112*KiB);
        auto rows=ub.GetWithOffset<float>(512,116*KiB);
        AscendC::DataCopy(gammaLocal,gg[j*128+lane*64],64);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(2);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        if constexpr (EARLY) PrepareScaledState64<N>(current,gammaLocal,work,rows);
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(3);
#if DELTA_BF
        {
            auto input=ub.GetWithOffset<bfloat16_t>(count,96*KiB);
            AscendC::DataCopy(input,dg[j*128*N+lane*count],count);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(deltaLocal,input,AscendC::RoundMode::CAST_NONE,count);AscendC::PipeBarrier<PIPE_V>();
        }
#else
        AscendC::DataCopy(deltaLocal,dg[j*128*N+lane*count],count);
#endif
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        if constexpr (!EARLY) PrepareScaledState64<N>(current,gammaLocal,work,rows);
        FinishState64<N>(deltaLocal,work,next);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(out[j*128*N+lane*count],next,count);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(0);
    }
#endif
}
