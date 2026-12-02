// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Isolated S5 L0C->L1 Y residency probe, read back via S8b in one launch.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_projection.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_y.h"

extern "C" __global__ __cube__ void chunk_kda_fwd_c32_y_probe(
    GM_ADDR qZero, GM_ADDR stateZero, GM_ADDR m, GM_ADDR corrected,
    GM_ADDR identity, GM_ADDR output)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,104*1024);
    pipe.InitBuffer(l0a,4*1024);
    pipe.InitBuffer(l0b,8*1024);
    pipe.InitBuffer(l0c,32*1024);
    AscendC::GlobalTensor<bfloat16_t> qGm,hGm,mGm,cGm,aGm,outGm;
    AscendC::GlobalTensor<float> dummy;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qZero));
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(stateZero));
    mGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(m));
    cGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(corrected));
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(identity));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    auto base=l1.Get<bfloat16_t>();
    KdaForward::Arch22::Chunk32::LoadProjectFactor32(base,qGm);
    KdaForward::Arch22::Chunk32::LoadProjectState128(base[8192],hGm);
    AscendC::Nd2NzParams small{};
    small.ndNum=1;small.nValue=32;small.dValue=32;small.srcDValue=32;
    small.dstNzNStride=1;small.dstNzC0Stride=32;
    AscendC::DataCopy(base[32768],mGm,small);
    KdaForward::Arch22::Chunk32::LoadProjectFactor32(base[34816],cGm);
    AscendC::DataCopy(base[49152],aGm,small);
    auto aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();
    auto cc=l0c.Get<float>();
    KdaForward::Arch22::Chunk32::ProjectState32<true>(
        base,base[8192],aa,bb,cc,dummy);
    KdaForward::Arch22::Chunk32::ComputeY32(
        base[32768],base[34816],base[40960],aa,bb,cc[4096]);
    KdaForward::Arch22::Chunk32::AccumulateOutput32(
        base[49152],base[40960],aa,bb,cc,outGm,128);
}
