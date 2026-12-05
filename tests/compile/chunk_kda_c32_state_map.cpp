// Complete online Prepare -> W/U/F/B -> state/attention, one MIX launch.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_map_full.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_map_rank.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_map_pool.h"
#ifndef MAP_FULL_ENTRY
#define MAP_FULL_ENTRY chunk_kda_c32_state_map_full
#endif
extern "C" __global__ __aicore__ void MAP_FULL_ENTRY(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,
    GM_ADDR dt,GM_ADDR initial,GM_ADDR workspace,GM_ADDR output,
    GM_ADDR final,GM_ADDR config,GM_ADDR factors,uint64_t sync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(sync);
    using namespace KdaForward::Arch22::Chunk32;
    const auto* cfg=reinterpret_cast<const __gm__ StateMapFull::Config*>(config);
    if((cfg->heads!=4 && cfg->heads!=8) || cfg->chunks==0)return;
    if constexpr(KDA_MAP_RANK_UPDATE)if(cfg->dual)return;
    if constexpr(KDA_MAP_POOL) {
        RankPool::Run(q,k,v,g,beta,alog,dt,initial,workspace,output,final,config,factors);return;
    }
#if defined(KDA_MAP_TRACE) && defined(__DAV_C220_CUBE__)
    const uint64_t bytes=cfg->dual?StateMapFull::Product<true>::Bytes:StateMapFull::Product<false>::Bytes;
    auto trace=reinterpret_cast<__gm__ uint32_t*>(workspace+StateMapFull::ProductsOffset+cfg->heads*cfg->chunks*bytes+Repair::Group()*128);
    AscendC::WriteGmBypassDCache<uint32_t>(trace,uint32_t(AscendC::GetSystemCycle()));
#endif
    if constexpr(KDA_MAP_MATRIX_ADD || KDA_MAP_RANK_UPDATE)StateMapFull::InitIdentity(workspace);
    Repair::PrepareAll(q,k,g,beta,alog,dt,workspace,factors,config);
    AscendC::SyncAll<false>();
#if defined(KDA_MAP_TRACE) && defined(__DAV_C220_CUBE__)
    AscendC::WriteGmBypassDCache<uint32_t>(trace+1,uint32_t(AscendC::GetSystemCycle()));
#endif
    if(cfg->dual)StateMapFull::Generate<true>(factors,v,workspace,config);
    else StateMapFull::Generate<false>(factors,v,workspace,config);
    AscendC::SyncAll<false>();
#if defined(KDA_MAP_TRACE) && defined(__DAV_C220_CUBE__)
    AscendC::WriteGmBypassDCache<uint32_t>(trace+2,uint32_t(AscendC::GetSystemCycle()));
#endif
    if constexpr(KDA_MAP_RANK_UPDATE)StateMapFull::ConsumeRank(factors,initial,workspace,output,final,config);
    else if(cfg->dual)StateMapFull::Consume<true>(factors,initial,workspace,output,final,config);
    else StateMapFull::Consume<false>(factors,initial,workspace,output,final,config);
#if defined(KDA_MAP_TRACE)
    AscendC::SyncAll<false>();
#if defined(__DAV_C220_CUBE__)
    AscendC::WriteGmBypassDCache<uint32_t>(trace+3,uint32_t(AscendC::GetSystemCycle()));
#endif
#endif
}
