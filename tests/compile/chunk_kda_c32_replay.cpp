// Private diagnostic entry. No public schema, routing or OPP change.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_pc.h"
#ifndef REPLAY_MODE
#define REPLAY_MODE 0
#endif
#ifndef REPLAY_ENTRY
#define REPLAY_ENTRY chunk_kda_c32_replay
#endif
extern "C" __global__ __aicore__ void REPLAY_ENTRY(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR aLog,
    GM_ADDR dtBias,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR final,GM_ADDR tiling,GM_ADDR factors)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace KdaForward::Arch22::Chunk32;
    const auto *td=reinterpret_cast<const __gm__ FusedTilingData *>(tiling);
    if((td->gateFlags&8U)!=0 && td->headNum==8)
        RunProducerConsumer<false,false,REPLAY_MODE>(q,k,v,g,beta,aLog,dtBias,
            initial,workspace,output,final,tiling,factors);
    else if((td->gateFlags&4096U)!=0)
        RunProducerConsumer<true,true,REPLAY_MODE>(q,k,v,g,beta,aLog,dtBias,
            initial,workspace,output,final,tiling,factors);
    else
        RunProducerConsumer<true,false,REPLAY_MODE>(q,k,v,g,beta,aLog,dtBias,
            initial,workspace,output,final,tiling,factors);
}
