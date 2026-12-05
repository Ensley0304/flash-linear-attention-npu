// Private exact-repair candidate. All online Prepare and outputs stay in one launch.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_repair_prepare.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_repair_segment.h"
#ifndef REPAIR_ENTRY
#define REPAIR_ENTRY chunk_kda_c32_exact_repair
#endif
#ifndef REPAIR_D_BF16
#define REPAIR_D_BF16 false
#endif
#ifndef REPAIR_DELTA_BF16
#define REPAIR_DELTA_BF16 true
#endif
#ifndef REPAIR_EARLY_GAMMA
#define REPAIR_EARLY_GAMMA true
#endif
extern "C" __global__ __aicore__ void REPAIR_ENTRY(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,
    GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR unusedFinal,GM_ADDR config,GM_ADDR factors,uint64_t sync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(sync);
    using namespace KdaForward::Arch22::Chunk32::Repair;
    const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);
    const uint32_t group=Group();
#if defined(__DAV_C220_CUBE__)
    auto phase=reinterpret_cast<__gm__ uint32_t*>(workspace+DecisionOffset+group*384);
    if(cfg->exportState&2U)AscendC::WriteGmBypassDCache<uint32_t>(phase+1,uint32_t(AscendC::GetSystemCycle()));
#endif
    PrepareAll(q,k,g,beta,alog,dt,workspace,factors,config);
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    if(cfg->exportState&2U)AscendC::WriteGmBypassDCache<uint32_t>(phase+2,uint32_t(AscendC::GetSystemCycle()));
#endif
    for(uint32_t j=0;j<cfg->jobs;++j)if(cfg->job[j].group==group)
        SegmentPass<true,REPAIR_D_BF16,REPAIR_EARLY_GAMMA,REPAIR_DELTA_BF16>(
            factors,v,initial,workspace,output,config,j);
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    if(cfg->exportState&2U)AscendC::WriteGmBypassDCache<uint32_t>(phase+3,uint32_t(AscendC::GetSystemCycle()));
#endif
    for(uint32_t wave=1;wave<cfg->waves;++wave) {
        for(uint32_t j=0;j<cfg->jobs;++j)
            if(cfg->job[j].group==group && cfg->job[j].segment==wave)
                SegmentPass<false,REPAIR_D_BF16,REPAIR_EARLY_GAMMA,REPAIR_DELTA_BF16>(
                    factors,v,initial,workspace,output,config,j);
        AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
        if(cfg->exportState&2U)AscendC::WriteGmBypassDCache<uint32_t>(phase+3+wave,uint32_t(AscendC::GetSystemCycle()));
#endif
    }
}
