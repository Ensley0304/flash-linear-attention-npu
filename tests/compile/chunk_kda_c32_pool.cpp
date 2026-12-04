#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_pool.h"
#ifndef KDA_POOL_PRODUCERS
#define KDA_POOL_PRODUCERS 12
#endif
#ifndef POOL_ENTRY
#define POOL_ENTRY chunk_kda_c32_pool12
#endif
extern "C" __global__ __aicore__ void POOL_ENTRY(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR aLog,
    GM_ADDR dtBias,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR final,GM_ADDR tiling,GM_ADDR factors,uint64_t sync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(sync);
    KdaForward::Arch22::Chunk32::RunPreparePool<KDA_POOL_PRODUCERS>(
        q,k,v,g,beta,aLog,dtBias,initial,workspace,output,final,tiling);
}
