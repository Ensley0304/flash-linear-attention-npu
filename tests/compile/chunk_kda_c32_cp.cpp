// Private complete online CP prototype, never selected by the public router.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_repair_prepare.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_cp_segment.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_cp_merge.h"
#ifndef CP_ENTRY
#define CP_ENTRY chunk_kda_c32_cp_full
#endif
#ifndef CP_D_BF16
#define CP_D_BF16 false
#endif
#ifndef CP_DELTA_BF16
#define CP_DELTA_BF16 true
#endif
#ifndef CP_EARLY_GAMMA
#define CP_EARLY_GAMMA true
#endif
extern "C" __global__ __aicore__ void CP_ENTRY(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,
    GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR unusedFinal,GM_ADDR config,GM_ADDR factors,uint64_t sync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(sync);
    using namespace KdaForward::Arch22::Chunk32::Cp;
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t group=Group(),heads=uint32_t(cfg->heads),segments=uint32_t(cfg->waves);
    if(heads!=4 || segments<2 || heads*(segments-1)>Groups || heads*segments>MaxJobs)return;
#if defined(KDA_CP_TRACE) && defined(__DAV_C220_CUBE__)
    auto trace=reinterpret_cast<__gm__ uint32_t*>(workspace+TraceOffset+group*128);
    AscendC::WriteGmBypassDCache<uint32_t>(trace,uint32_t(AscendC::GetSystemCycle()));
#endif
    KdaForward::Arch22::Chunk32::Repair::PrepareAll(q,k,g,beta,alog,dt,workspace,factors,config);
    AscendC::SyncAll<false>();
#if defined(KDA_CP_TRACE) && defined(__DAV_C220_CUBE__)
    AscendC::WriteGmBypassDCache<uint32_t>(trace+1,uint32_t(AscendC::GetSystemCycle()));
#endif
    if(group<heads*(segments-1)) {
        const uint32_t head=group%heads,segment=group/heads,j=head*segments+segment;
        if(segment==0) {
            SegmentPass<0,false,true,CP_D_BF16,CP_EARLY_GAMMA,CP_DELTA_BF16>(
                factors,v,initial,workspace,output,config,j,nullptr,
                workspace+SeedOffset+StateSlot(head,1,segments));
        } else {
            SegmentPass<0,false,false,CP_D_BF16,CP_EARLY_GAMMA,CP_DELTA_BF16>(
                factors,v,initial,workspace,output,config,j,nullptr,workspace+GOffset+StateSlot(head,segment,segments));
            SegmentPass<1,true,false,CP_D_BF16,CP_EARLY_GAMMA,CP_DELTA_BF16>(
                factors,v,initial,workspace,output,config,j,nullptr,workspace+FOffset+StateSlot(head,segment,segments));
        }
    }
    AscendC::SyncAll<false>();
#if defined(KDA_CP_TRACE) && defined(__DAV_C220_CUBE__)
    AscendC::WriteGmBypassDCache<uint32_t>(trace+2,uint32_t(AscendC::GetSystemCycle()));
#endif
    for(uint32_t segment=1;segment+1<segments;++segment) {
        if(group<heads)MergeSeed(workspace,group,segment,segments);
        AscendC::SyncAll<false>();
    }
#if defined(KDA_CP_TRACE) && defined(__DAV_C220_CUBE__)
    AscendC::WriteGmBypassDCache<uint32_t>(trace+3,uint32_t(AscendC::GetSystemCycle()));
#endif
    if(group<heads*(segments-1)) {
        const uint32_t head=group%heads,segment=group/heads+1,j=head*segments+segment;
        SegmentPass<2,false,true,CP_D_BF16,CP_EARLY_GAMMA,CP_DELTA_BF16>(
            factors,v,initial,workspace,output,config,j,workspace+SeedOffset+StateSlot(head,segment,segments),
            segment+1==segments && cfg->exportState ? workspace+FinalOffset+head*StateBytes : nullptr);
    }
#if defined(KDA_CP_TRACE)
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    AscendC::WriteGmBypassDCache<uint32_t>(trace+4,uint32_t(AscendC::GetSystemCycle()));
#endif
#endif
}
