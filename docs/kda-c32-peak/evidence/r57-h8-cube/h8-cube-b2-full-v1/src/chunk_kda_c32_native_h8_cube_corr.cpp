// Private true complete forward, online raw inputs only. No public route.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_native_h8_cube_corr.h"
#ifndef NATIVE_ENTRY
#define NATIVE_ENTRY chunk_kda_c32_native_resident
#endif
extern "C" __global__ __aicore__ void NATIVE_ENTRY(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,
    GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR final,GM_ADDR config,GM_ADDR unused,uint64_t sync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);AscendC::SetSyncBaseAddr(sync);
    using namespace KdaForward::Arch22::Chunk32;
    const auto* cfg=reinterpret_cast<const __gm__ NativeH8CubeCorr::Config*>(config);
    if((cfg->heads!=4 && cfg->heads!=8) || cfg->chunks==0 || cfg->dual)return;
    if(cfg->hasInitial && cfg->reserved>1)return; // private prototype: model zero-init varlen only
    if(cfg->heads!=8 || cfg->reserved!=1 || cfg->hasInitial)return; // private H8 dense eight-slot/two-band pipeline
    NativeH8CubeCorr::Run(q,k,v,g,beta,alog,dt,initial,workspace,output,final,config,unused);
}
