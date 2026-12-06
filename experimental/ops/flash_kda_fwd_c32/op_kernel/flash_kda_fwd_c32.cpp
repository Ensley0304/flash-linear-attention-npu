// Independent experimental full forward; all mathematical bodies are frozen S2 snapshots.
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "flash_kda_fwd_c32_tiling_key.h"
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
#include "variant_bodies.h"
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
        FLC32V01_KdaForward::FLC32V01_Arch22::FLC32V01_Chunk32::FLC32V01_CoreH4CubeCorr::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==2) {
        FLC32V02_KdaForward::FLC32V02_Arch22::FLC32V02_Chunk32::FLC32V02_CoreH4CubeCorr::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==3) {
        FLC32V03_KdaForward::FLC32V03_Arch22::FLC32V03_Chunk32::FLC32V03_CoreCuParallel::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==4) {
        FLC32V04_KdaForward::FLC32V04_Arch22::FLC32V04_Chunk32::FLC32V04_CoreCuParallel::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==5) {
        FLC32V05_KdaForward::FLC32V05_Arch22::FLC32V05_Chunk32::FLC32V05_CoreH8CubeCorr::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==6) {
        FLC32V06_KdaForward::FLC32V06_Arch22::FLC32V06_Chunk32::FLC32V06_CoreCuCubeCorr::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==7) {
        FLC32V07_KdaForward::FLC32V07_Arch22::FLC32V07_Chunk32::FLC32V07_CoreCuCubeCorr::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==8) {
        FLC32V08_KdaForward::FLC32V08_Arch22::FLC32V08_Chunk32::FLC32V08_CoreH4CubeCorrTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==9) {
        FLC32V09_KdaForward::FLC32V09_Arch22::FLC32V09_Chunk32::FLC32V09_CoreH4CubeCorrTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==10) {
        FLC32V10_KdaForward::FLC32V10_Arch22::FLC32V10_Chunk32::FLC32V10_CoreCuParallelTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==11) {
        FLC32V11_KdaForward::FLC32V11_Arch22::FLC32V11_Chunk32::FLC32V11_CoreCuParallelTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==12) {
        FLC32V12_KdaForward::FLC32V12_Arch22::FLC32V12_Chunk32::FLC32V12_CoreH8CubeCorrTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==13) {
        FLC32V13_KdaForward::FLC32V13_Arch22::FLC32V13_Chunk32::FLC32V13_CoreCuCubeCorrTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
    else if constexpr(NATIVE_VARIANT==14) {
        FLC32V14_KdaForward::FLC32V14_Arch22::FLC32V14_Chunk32::FLC32V14_CoreCuCubeCorrTail::Run<ACTIVE_AIC>(
            q,k,v,g,beta,alog,dt,nullptr,userWorkspace,output,nullptr,tiling,tiling+48);
    }
#endif
}
