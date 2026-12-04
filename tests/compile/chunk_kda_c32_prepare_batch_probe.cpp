// Private real S0 component. No Cube/recurrent work, never a FULL benchmark.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_prepare.h"
#ifndef PREPARE_PROBE_ENTRY
#define PREPARE_PROBE_ENTRY chunk_kda_c32_prepare_probe
#endif
#ifndef PREPARE_PROBE_DUMP
#define PREPARE_PROBE_DUMP true
#endif
extern "C" __global__ __aicore__ void PREPARE_PROBE_ENTRY(
    GM_ADDR q,GM_ADDR k,GM_ADDR g,GM_ADDR beta,GM_ADDR aLog,GM_ADDR dtBias,
    GM_ADDR records,GM_ADDR norms,GM_ADDR metadata,GM_ADDR unused0,
    GM_ADDR unused1,GM_ADDR tiling,GM_ADDR unused2,uint64_t sync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(sync);
#if defined(__DAV_C220_VEC__)
    using namespace KdaForward::Arch22::Chunk32;
    AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub,UbBytes);
    const auto *words=reinterpret_cast<const __gm__ uint64_t *>(tiling);
    const uint32_t steps=words[0],heads=words[1],lane=AscendC::GetSubBlockIdx();
    AscendC::GlobalTensor<bfloat16_t> qg,kg,record;
    AscendC::GlobalTensor<float> gg,bg,ag,dtg,ng,mg;
    qg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q));
    kg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k));
    gg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(g));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta));
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(aLog));
    dtg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dtBias));
    ng.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(norms));
    mg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(metadata));
    for(uint32_t job=lane;job<steps*heads;job+=2) {
        const uint32_t token=(job/heads)*Chunk,head=job%heads,bank=(job/heads)&1U;
        record.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(records+uint64_t(job)*RecordBytes));
        PrepareGatePrefix32(ub,gg,bg,ag,dtg,token,head,heads,bank,-5.0F);
        for(uint32_t half=0;half<2;++half) {
            PrepareFactors32<true,true,false>(ub,qg,kg,gg,bg,ag,dtg,record,
                token,head,heads,half,bank,0.08838834764831845F,-5.0F);
            if constexpr (PREPARE_PROBE_DUMP) {
                auto qn=ub.GetWithOffset<float>(2048,WorkUb+32*KiB);
                auto kn=ub.GetWithOffset<float>(2048,WorkUb+40*KiB);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopy(ng[uint64_t(job)*8192+half*4096],qn,2048);
                AscendC::DataCopy(ng[uint64_t(job)*8192+half*4096+2048],kn,2048);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            }
        }
        const uint32_t meta=MetadataUb+bank*2*KiB;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(mg[job*512],ub.GetWithOffset<float>(Chunk,meta),Chunk);
        AscendC::DataCopy(mg[job*512+32],ub.GetWithOffset<float>(128,meta+128),128);
        if constexpr (PREPARE_PROBE_DUMP) {
            AscendC::DataCopy(mg[job*512+160],ub.GetWithOffset<float>(128,meta+640),128);
            AscendC::DataCopy(mg[job*512+288],ub.GetWithOffset<float>(128,meta+1152),128);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
}
