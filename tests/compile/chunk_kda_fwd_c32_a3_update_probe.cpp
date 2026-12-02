// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Isolated S4/S7 Vector probe; not a production stage launch.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_update.h"

extern "C" __global__ __vector__ void chunk_kda_fwd_c32_update_probe(
    GM_ADDR values, GM_ADDR d, GM_ADDR beta, GM_ADDR oldState,
    GM_ADDR delta, GM_ADDR gamma, GM_ADDR corrected, GM_ADDR newState)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> s4;
    AscendC::TBuf<AscendC::TPosition::VECCALC> s7;
    pipe.InitBuffer(s4, 28 * 1024);
    pipe.InitBuffer(s7, 136 * 1024);
    auto v=s4.GetWithOffset<bfloat16_t>(2048,0);
    auto dLocal=s4.GetWithOffset<float>(2048,4096);
    auto betaLocal=s4.GetWithOffset<float>(16,12288);
    auto s4Work=s4.GetWithOffset<float>(2048,12544);
    auto c=s4.GetWithOffset<bfloat16_t>(2048,20736);
    auto h=s7.GetWithOffset<bfloat16_t>(8192,0);
    auto deltaLocal=s7.GetWithOffset<float>(8192,16384);
    auto gammaLocal=s7.GetWithOffset<float>(64,49152);
    auto s7Work=s7.GetWithOffset<float>(8192,49664);
    auto next=s7.GetWithOffset<bfloat16_t>(8192,82432);
    auto rowScale=s7.GetWithOffset<float>(512,98816);
    AscendC::GlobalTensor<bfloat16_t> vGm,hGm,cGm,nGm;
    AscendC::GlobalTensor<float> dGm,bGm,deltaGm,gGm;
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(values));
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(d));
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta));
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(oldState));
    deltaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(delta));
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gamma));
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(corrected));
    nGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(newState));
    AscendC::DataCopy(v,vGm,2048);
    AscendC::DataCopy(dLocal,dGm,2048);
    AscendC::DataCopy(betaLocal,bGm,16);
    AscendC::DataCopy(h,hGm,8192);
    AscendC::DataCopy(deltaLocal,deltaGm,8192);
    AscendC::DataCopy(gammaLocal,gGm,64);
    KdaForward::Arch22::Chunk32::CorrectValues16(v,dLocal,betaLocal,s4Work,c);
    KdaForward::Arch22::Chunk32::UpdateState64(
        h,deltaLocal,gammaLocal,s7Work,rowScale,next);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(cGm,c,2048);
    AscendC::DataCopy(nGm,next,8192);
}
