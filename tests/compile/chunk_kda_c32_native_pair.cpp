// Complete online two-head interleaving, private raw14 MIX only.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_native_pair.h"
#ifndef NATIVE_ENTRY
#define NATIVE_ENTRY chunk_kda_c32_native_pair
#endif
extern "C" __global__ __aicore__ void NATIVE_ENTRY(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,
    GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR final,GM_ADDR config,GM_ADDR unused,uint64_t sync){
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);AscendC::SetSyncBaseAddr(sync);
    using namespace KdaForward::Arch22::Chunk32;
    static_assert((NativeResident::Bands==1 || NativeResident::Bands==2) && KDA_NATIVE_PACKED_GAMMA && KDA_C32_Y_FULL_FIX);
    static_assert(!KDA_NATIVE_TRACE && !KDA_NATIVE_V_BATCH && !KDA_NATIVE_MERGED_READY);
    const auto* cfg=reinterpret_cast<const __gm__ NativeResident::Config*>(config);
    if((cfg->heads!=4 && cfg->heads!=8) || cfg->chunks==0 || cfg->dual)return;
    NativePair::RunPair(q,k,v,g,beta,alog,dt,initial,workspace,output,final,config);
}
