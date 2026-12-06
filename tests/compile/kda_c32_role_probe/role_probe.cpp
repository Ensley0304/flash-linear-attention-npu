// Complete raw-input diagnostic sibling; no factors are supplied by the host.
#include "kernel_operator.h"
#include "role_cu_cube_corr.h"
#ifndef ROLE_ENTRY
#define ROLE_ENTRY kda_c32_role_off
#endif
#ifndef ROLE_TRACE
#define ROLE_TRACE false
#endif
extern "C" __global__ __aicore__ void ROLE_ENTRY(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,
    GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR diagnostics,GM_ADDR config,GM_ADDR cu,uint64_t sync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);AscendC::SetSyncBaseAddr(sync);
    using namespace KdaForward::Arch22::Chunk32;
    const auto* cfg=reinterpret_cast<const __gm__ RoleCuCubeCorr::Config*>(config);
    if(cfg->heads!=8 || cfg->chunks!=4096 || cfg->dual || cfg->hasInitial || cfg->exportState || cfg->reserved!=3)return;
    RoleCuCubeCorr::Run<20,ROLE_TRACE>(q,k,v,g,beta,alog,dt,initial,workspace,output,diagnostics,config,cu);
}
