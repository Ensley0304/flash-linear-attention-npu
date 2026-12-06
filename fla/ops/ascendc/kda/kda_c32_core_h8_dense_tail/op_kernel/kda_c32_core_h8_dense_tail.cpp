// Generated thin CANN entry from the validated complete configuration.
#include "kernel_operator.h"
#include "lib/matmul_intf.h" // CANN true-MIX wrapper calls matmul::clearWorkspace.
#include "kda_c32_core_h8_dense_tail_tiling_key.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
#define KDA_C32_PREPARE_QK_BATCH true
#define KDA_C32_FACTOR_SUB_BATCH true
#define KDA_C32_INDEPENDENT_Y_INPUTS false
#define KDA_C32_SCORE_ORDER 1
#define KDA_C32_NEXT_INPUT_POLICY 0
#define KDA_C32_BULK_COPY true
#define KDA_C32_SLOT_PIPELINE true
#define KDA_D_BRIDGE_BF16 true
#define KDA_EARLY_GAMMA true
#define KDA_DELTA_BRIDGE_BF16 true
#define KDA_REPLAY_SYNC_BASE 1
#define KDA_NATIVE_VALUE_BANDS 2
#define KDA_C32_Y_FULL_FIX true
#define KDA_NATIVE_TRACE false
#define KDA_NATIVE_PACKED_GAMMA true
#define KDA_NATIVE_V_BATCH false
#define KDA_NATIVE_MERGED_READY false
#define KDA_NATIVE_PAIR_WAVEFRONT false
#define KDA_NATIVE_PACK_V false
#define KDA_NATIVE_SINGLE_FREE false
#define KDA_C32_GATE_INPUT_BATCH true
#define KDA_NATIVE_GATE_PREINDEX true
#define KDA_C32_GATE_PREFIX_REPEAT_SCAN true
#include "../../chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_core_h8_cube_corr_tail.h"
#endif
template<uint32_t NATIVE_VARIANT,uint32_t ACTIVE_AIC>
__global__ __aicore__ void kda_c32_core_h8_dense_tail(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,
    GM_ADDR dt,GM_ADDR cu,GM_ADDR output,GM_ADDR workspace,GM_ADDR tiling)
{
    static_assert(NATIVE_VARIANT==12);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    static_assert(ACTIVE_AIC==20 || ACTIVE_AIC==24);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    GM_ADDR userWorkspace=AscendC::GetUserWorkspace(workspace);
    KdaForward::Arch22::Chunk32::CoreH8CubeCorrTail::Run<ACTIVE_AIC>(
        q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
#endif
}
