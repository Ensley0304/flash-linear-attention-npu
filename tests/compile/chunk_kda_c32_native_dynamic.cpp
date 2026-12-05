// Private raw14 MIX complete forward, no precomputed factors or state.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_native_dynamic.h"
#ifndef NATIVE_ENTRY
#define NATIVE_ENTRY chunk_kda_c32_native_dynamic
#endif
#ifndef KDA_NATIVE_DYNAMIC_HEADS
#define KDA_NATIVE_DYNAMIC_HEADS 8
#endif
extern "C" __global__ __aicore__ void NATIVE_ENTRY(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,
    GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR final,GM_ADDR config,GM_ADDR cu,uint64_t sync){
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);AscendC::SetSyncBaseAddr(sync);
    using namespace KdaForward::Arch22::Chunk32;
    static_assert(KDA_NATIVE_PACKED_GAMMA && KDA_C32_Y_FULL_FIX && !KDA_NATIVE_TRACE);
    const auto* cfg=reinterpret_cast<const __gm__ NativeResident::Config*>(config);
    if(cfg->heads!=KDA_NATIVE_DYNAMIC_HEADS || !cfg->chunks || cfg->dual || (cfg->hasInitial && cfg->reserved>1))return;
    NativeDynamic::RunDynamic<KDA_NATIVE_DYNAMIC_HEADS>(q,k,v,g,beta,alog,dt,initial,workspace,output,final,config,cu);
}
