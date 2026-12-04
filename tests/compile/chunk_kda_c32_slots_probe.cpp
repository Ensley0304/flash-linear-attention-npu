#include "kernel_operator.h"
#include <type_traits>
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_slots.h"
#ifndef ENTRY
#define ENTRY slots_probe
#endif
#ifndef PROBE_DELTA_BF16
#define PROBE_DELTA_BF16 false
#endif
#ifndef PROBE_D_BF16
#define PROBE_D_BF16 false
#endif
#ifndef PROBE_N
#define PROBE_N 128
#endif
#ifndef PROBE_COLUMN_BAND
#define PROBE_COLUMN_BAND true
#endif
#ifndef SLOT_PROBE_SERIAL
#define SLOT_PROBE_SERIAL false
#endif
#ifndef SLOT_PROBE_OUTPUT_LAG
#define SLOT_PROBE_OUTPUT_LAG false
#endif
using namespace KdaForward::Arch22::Chunk32;
extern "C" __global__ __aicore__ void ENTRY(GM_ADDR kp,GM_ADDR qp,GM_ADDR st,
    GM_ADDR kr,GM_ADDR m,GM_ADDR corr,GM_ADDR a,GM_ADDR dout,GM_ADDR deltaout,
    GM_ADDR oout,GM_ADDR receipt,GM_ADDR tiling,GM_ADDR unused,uint64_t syncBase) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(syncBase);
#if defined(__DAV_C220_CUBE__)
    constexpr uint32_t N=PROBE_N;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> la;
    AscendC::TBuf<AscendC::TPosition::B2> lb;
    AscendC::TBuf<AscendC::TPosition::CO1> lc;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(la,SlotsL0ABytes);
    pipe.InitBuffer(lb,SlotsL0BBytes);pipe.InitBuffer(lc,L0CBytes);
    auto nz=l1.Get<bfloat16_t>();
    ConsumerL0Slots slots;slots.Init(la.Get<bfloat16_t>(),lb.Get<bfloat16_t>(),lc.Get<float>());
    slots.BeginTask();
    const uint32_t steps=*reinterpret_cast<__gm__ uint64_t *>(tiling);
    AscendC::GlobalTensor<bfloat16_t> gkp,gqp,gst,gkr,gm,gc,ga,go;
    using ProbeDeltaType=typename std::conditional<PROBE_DELTA_BF16,bfloat16_t,float>::type;
    AscendC::GlobalTensor<ProbeDeltaType> gdelta;
    using ProbeDType=typename std::conditional<PROBE_D_BF16,bfloat16_t,float>::type;
    AscendC::GlobalTensor<ProbeDType> gd;
    gkp.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kp));
    gqp.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qp));
    gst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(st));
    gkr.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kr));
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(m));
    gc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(corr));
    ga.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(a));
    gd.SetGlobalBuffer(reinterpret_cast<__gm__ ProbeDType *>(dout));
    gdelta.SetGlobalBuffer(reinterpret_cast<__gm__ ProbeDeltaType *>(deltaout));
    go.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(oout));
    for(uint32_t j=0;j<steps;++j) {
        const uint32_t bank=j&1U,pb=bank*4096,cb=bank*4096,mb=bank*1024,sb=bank*16384;
        LoadProjectFactor32(nz[KplusL1/2+pb],gkp[j*4096]);
        LoadProjectFactor32(nz[QplusL1/2+pb],gqp[j*4096]);
        LoadProjectFactor32(nz[KresL1/2+pb],gkr[j*4096]);
        LoadProjectState128<N>(nz[StateL1/2+sb],gst[j*128*N]);
        LoadProjectFactor32<32>(nz[ML1/2+mb],gm[j*1024]);
        LoadProjectFactor32<32>(nz[AL1/2+mb],ga[j*1024]);
        LoadProjectFactor32<N>(nz[CcorrL1/2+cb],gc[j*32*N]);
        slots.LoadD<N>(nz[KplusL1/2+pb],nz[StateL1/2+sb]);
        slots.IssueD<N,true>(gd[j*32*N]);
        if constexpr (SLOT_PROBE_SERIAL) AscendC::PipeBarrier<PIPE_ALL>();
        slots.PreloadKres(nz[KresL1/2+pb]);
        slots.IssueE<N>(nz[QplusL1/2+pb],bank);
        if constexpr (SLOT_PROBE_SERIAL) AscendC::PipeBarrier<PIPE_ALL>();
        if(SLOT_PROBE_OUTPUT_LAG && j>0) {
            const uint32_t previous=bank^1U;
            slots.IssueOutput<N>(nz[AL1/2+previous*1024],go[(j-1)*32*N],N,previous,j-1);
        }
        slots.LoadY<N>(nz[ML1/2+mb],nz[CcorrL1/2+cb]);
        slots.IssueY<N,PROBE_COLUMN_BAND>(nz[YL1/2+cb]);
        if constexpr (SLOT_PROBE_SERIAL) AscendC::PipeBarrier<PIPE_ALL>();
        slots.IssueDelta<N>(nz[YL1/2+cb],gdelta[j*128*N],bank);
        if constexpr (SLOT_PROBE_SERIAL) AscendC::PipeBarrier<PIPE_ALL>();
        if(!SLOT_PROBE_OUTPUT_LAG || j+1==steps)
            slots.IssueOutput<N>(nz[AL1/2+mb],go[j*32*N],N,bank,j);
    }
    slots.EndTask();slots.Release();
#endif
}
