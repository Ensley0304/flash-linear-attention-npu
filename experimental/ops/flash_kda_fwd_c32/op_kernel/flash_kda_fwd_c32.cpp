// A2/A3 complete forward; named route configurations share arch22 components.
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "flash_kda_fwd_c32_tiling_key.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
#include "arch22/flash_kda_fwd_c32/flash_kda_fwd_c32.h"
#endif

template<uint32_t NATIVE_VARIANT,uint32_t ACTIVE_AIC>
__global__ __aicore__ void flash_kda_fwd_c32(
    GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,GM_ADDR alog,
    GM_ADDR dt,GM_ADDR initial,GM_ADDR cu,GM_ADDR chunkIndices,GM_ADDR output,GM_ADDR workspace,GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    static_assert(NATIVE_VARIANT>=1 && NATIVE_VARIANT<=14);
    static_assert(ACTIVE_AIC==20 || ACTIVE_AIC==24);
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
    (void)initial;(void)cu;(void)chunkIndices;
    GM_ADDR userWorkspace=AscendC::GetUserWorkspace(workspace);
    if constexpr(NATIVE_VARIANT==1) {
        FlashKdaC32::H4DenseShort::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==2) {
        FlashKdaC32::H4DenseLong::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==3) {
        FlashKdaC32::H4VarlenShort::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==4) {
        FlashKdaC32::H4VarlenLong::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==5) {
        FlashKdaC32::H8Dense::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==6) {
        FlashKdaC32::H8VarlenShort::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==7) {
        FlashKdaC32::H8VarlenLong::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==8) {
        FlashKdaC32::H4DenseShortTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==9) {
        FlashKdaC32::H4DenseLongTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==10) {
        FlashKdaC32::H4VarlenShortTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==11) {
        FlashKdaC32::H4VarlenLongTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==12) {
        FlashKdaC32::H8DenseTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==13) {
        FlashKdaC32::H8VarlenShortTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==14) {
        FlashKdaC32::H8VarlenLongTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
#endif
}
