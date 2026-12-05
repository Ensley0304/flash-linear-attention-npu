// Private FULL: raw inputs, online Prepare/W/U/state/output in one MIX launch.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_wu_pool.h"
#ifndef WU_POOL_PRODUCERS
#define WU_POOL_PRODUCERS 12
#endif
#ifndef REPLAY_ENTRY
#define REPLAY_ENTRY chunk_kda_c32_wu_pool12
#endif
extern "C" __global__ __aicore__ void REPLAY_ENTRY(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,
    GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR final,GM_ADDR tiling,GM_ADDR factors,uint64_t sync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(sync);
    KdaForward::Arch22::Chunk32::RunWuPool<WU_POOL_PRODUCERS>(
        q,k,v,g,beta,alog,dt,initial,workspace,output,final,tiling);
}
