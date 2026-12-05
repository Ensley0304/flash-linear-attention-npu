// Private diagnostic entry. No public schema, routing or OPP change.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_pc.h"
#ifndef REPLAY_MODE
#define REPLAY_MODE 0
#endif
#ifndef REPLAY_ENTRY
#define REPLAY_ENTRY chunk_kda_c32_replay
#endif
#ifndef KDA_C32_BULK_COPY
#define KDA_C32_BULK_COPY false
#endif
#ifndef KDA_C32_SLOT_PIPELINE
#define KDA_C32_SLOT_PIPELINE false
#endif
#ifndef KDA_D_BRIDGE_BF16
#define KDA_D_BRIDGE_BF16 false
#endif
#ifndef KDA_DELTA_BRIDGE_BF16
#define KDA_DELTA_BRIDGE_BF16 false
#endif
#ifndef KDA_EARLY_GAMMA
#define KDA_EARLY_GAMMA false
#endif
#ifndef KDA_C32_FAST_CONSUMER
#define KDA_C32_FAST_CONSUMER false
#endif
#ifndef KDA_C32_LAG_OUTPUT
#define KDA_C32_LAG_OUTPUT false
#endif
#ifndef KDA_REPLAY_SYNC_BASE
#define KDA_REPLAY_SYNC_BASE 0
#endif
extern "C" __global__ __aicore__ void REPLAY_ENTRY(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR aLog,
    GM_ADDR dtBias,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR final,GM_ADDR tiling,GM_ADDR factors
#if KDA_REPLAY_SYNC_BASE
    ,uint64_t hardwareSyncBase
#endif
    )
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if KDA_REPLAY_SYNC_BASE
    AscendC::SetSyncBaseAddr(hardwareSyncBase);
#endif
    using namespace KdaForward::Arch22::Chunk32;
    const auto *td=reinterpret_cast<const __gm__ FusedTilingData *>(tiling);
    if((td->gateFlags&8U)!=0 && td->headNum==8)
        RunProducerConsumer<KDA_C32_FAST_CONSUMER,KDA_C32_LAG_OUTPUT,REPLAY_MODE,KDA_C32_BULK_COPY,KDA_C32_SLOT_PIPELINE,KDA_D_BRIDGE_BF16,KDA_EARLY_GAMMA,KDA_DELTA_BRIDGE_BF16>(q,k,v,g,beta,aLog,dtBias,
            initial,workspace,output,final,tiling,factors);
    else if((td->gateFlags&4096U)!=0)
        RunProducerConsumer<true,KDA_C32_LAG_OUTPUT,REPLAY_MODE,KDA_C32_BULK_COPY,KDA_C32_SLOT_PIPELINE,KDA_D_BRIDGE_BF16,KDA_EARLY_GAMMA,KDA_DELTA_BRIDGE_BF16>(q,k,v,g,beta,aLog,dtBias,
            initial,workspace,output,final,tiling,factors);
    else
        RunProducerConsumer<true,KDA_C32_LAG_OUTPUT,REPLAY_MODE,KDA_C32_BULK_COPY,KDA_C32_SLOT_PIPELINE,KDA_D_BRIDGE_BF16,KDA_EARLY_GAMMA,KDA_DELTA_BRIDGE_BF16>(q,k,v,g,beta,aLog,dtBias,
            initial,workspace,output,final,tiling,factors);
}
