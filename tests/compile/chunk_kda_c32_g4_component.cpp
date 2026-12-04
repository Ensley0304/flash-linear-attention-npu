// Private real S0 component. No Cube/recurrent work, never a FULL benchmark.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_prepare.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_solve.h"
#ifndef PREPARE_PROBE_ENTRY
#define PREPARE_PROBE_ENTRY chunk_kda_c32_prepare_probe
#endif
#ifndef PREPARE_PROBE_DUMP
#define PREPARE_PROBE_DUMP true
#endif
#ifndef PROBE_ORDER
#define PROBE_ORDER 0
#endif
#if defined(__DAV_C220_VEC__)
__aicore__ inline void SyntheticS2(AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    AscendC::GlobalTensor<bfloat16_t> record,uint32_t bank)
{
    using namespace KdaForward::Arch22::Chunk32;
    constexpr uint32_t W=WorkUb;
    auto scores=ub.GetWithOffset<float>(2048,W),inverse=ub.GetWithOffset<float>(1024,W+8*KiB);
    auto lower=ub.GetWithOffset<float>(1024,W+12*KiB),neg=ub.GetWithOffset<float>(32,W+16*KiB);
    auto row=ub.GetWithOffset<float>(32,W+16*KiB+128);
    auto base=ub.GetWithOffset<int32_t>(32,W+16*KiB+256),idx=ub.GetWithOffset<int32_t>(1024,W+20*KiB);
    auto gathered=ub.GetWithOffset<float>(1024,W+24*KiB),coeff=ub.GetWithOffset<float>(7936,W+28*KiB);
    auto mo=ub.GetWithOffset<bfloat16_t>(1024,W+60*KiB),ao=ub.GetWithOffset<bfloat16_t>(1024,W+62*KiB);
    auto beta=ub.GetWithOffset<float>(32,MetadataUb+bank*2*KiB);
    for(uint32_t i=0;i<2048;++i) scores.SetValue(i,float(int32_t(i%17)-8)*0.000125F);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    SolveScore32(scores,beta,inverse,lower,coeff,row,base,idx,gathered,neg,mo,ao);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(record[MA/2],mo,1024);AscendC::DataCopy(record[MA/2+1024],ao,1024);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}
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
        auto guard=ub.GetWithOffset<uint32_t>(1024,VUb);
        AscendC::Duplicate(guard,uint32_t(0x5a5a5a5a),1024);
        AscendC::PipeBarrier<PIPE_V>();
        PrepareGatePrefix32(ub,gg,bg,ag,dtg,token,head,heads,bank,-5.0F);
        for(uint32_t half=0;half<2;++half) {
            if constexpr(PROBE_ORDER==0) PrepareFactors32<true,true,false>(ub,qg,kg,gg,bg,ag,dtg,record,
                token,head,heads,half,bank,0.08838834764831845F,-5.0F);
            else if(half==0) PrepareFactors32<true,true,false,1>(ub,qg,kg,gg,bg,ag,dtg,record,
                token,head,heads,half,bank,0.08838834764831845F,-5.0F);
            else PrepareFactors32<true,true,false,(PROBE_ORDER==2 ? 1U : 2U)>(ub,qg,kg,gg,bg,ag,dtg,record,
                token,head,heads,half,bank,0.08838834764831845F,-5.0F);
            if constexpr (PREPARE_PROBE_DUMP) {
                const uint32_t normAt=(PROBE_ORDER==2 || (PROBE_ORDER==1 && half==0)) ? StateUb+half*16*KiB : WorkUb+32*KiB;
                auto qn=ub.GetWithOffset<float>(2048,normAt);
                auto kn=ub.GetWithOffset<float>(2048,normAt+8*KiB);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopy(ng[uint64_t(job)*8192+half*4096],qn,2048);
                AscendC::DataCopy(ng[uint64_t(job)*8192+half*4096+2048],kn,2048);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            }
        }
        if constexpr(PROBE_ORDER==2) {
            SyntheticS2(ub,record,bank);
            // Post-S2 cache bytes, not just the just-written pre-S2 values.
            for(uint32_t h=0;h<2;++h) {
                AscendC::DataCopy(ng[uint64_t(job)*8192+h*4096],ub.GetWithOffset<float>(2048,StateUb+h*16*KiB),2048);
                AscendC::DataCopy(ng[uint64_t(job)*8192+h*4096+2048],ub.GetWithOffset<float>(2048,StateUb+h*16*KiB+8*KiB),2048);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
        if constexpr(PROBE_ORDER!=0) {
            G4ProjectHalf<true>(ub,record,0,bank,0.08838834764831845F);
            if constexpr(PROBE_ORDER==2) G4ProjectHalf<true>(ub,record,1,bank,0.08838834764831845F);
            else G4ProjectHalf<false>(ub,record,1,bank,0.08838834764831845F);
        }
        if constexpr(PROBE_ORDER!=2) SyntheticS2(ub,record,bank);
        AscendC::GlobalTensor<uint32_t> guardGm;
        guardGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(records+uint64_t(job)*RecordBytes+172*KiB));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(guardGm,guard,1024);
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
