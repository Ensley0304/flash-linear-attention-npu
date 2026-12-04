#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_pool_schedule.h"
#ifndef POOL_MODE
#define POOL_MODE 0
#endif
#ifndef POOL_LAG
#define POOL_LAG false
#endif
#ifndef POOL_ENTRY
#define POOL_ENTRY chunk_kda_c32_pool12_full
#endif
extern "C" __global__ __aicore__ void POOL_ENTRY(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR aLog,
    GM_ADDR dtBias,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR final,GM_ADDR tiling,GM_ADDR factors,uint64_t sync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(sync);
    KdaForward::Arch22::Chunk32::RunPreparePoolScheduled<12,POOL_MODE,POOL_LAG>(
        q,k,v,g,beta,aLog,dtBias,initial,workspace,output,final,tiling,factors);
}
