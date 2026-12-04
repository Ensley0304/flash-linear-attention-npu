#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_pc.h"
#ifndef FIXED_MODE
#define FIXED_MODE 0
#endif
#ifndef FIXED_LAG
#define FIXED_LAG false
#endif
#ifndef FIXED_ENTRY
#define FIXED_ENTRY chunk_kda_c32_fixed8_full
#endif
extern "C" __global__ __aicore__ void FIXED_ENTRY(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR aLog,
    GM_ADDR dtBias,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR final,GM_ADDR tiling,GM_ADDR factors,uint64_t sync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(sync);
    using namespace KdaForward::Arch22::Chunk32;
    const auto *td=reinterpret_cast<const __gm__ FusedTilingData *>(tiling);
    if(td->headNum!=8 || td->taskCount!=8 || td->blockNum!=16 || (td->gateFlags&8U))return;
    RunProducerConsumer<true,FIXED_LAG,FIXED_MODE,true,true,true,true,true>(
        q,k,v,g,beta,aLog,dtBias,initial,workspace,output,final,tiling,factors);
}
