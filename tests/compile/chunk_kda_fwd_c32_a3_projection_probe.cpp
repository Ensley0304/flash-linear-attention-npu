// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Isolated S3 and S8a/S8b Cube probe; not a production stage launch.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_projection.h"

extern "C" __global__ __cube__ void chunk_kda_fwd_c32_projection_probe(
    GM_ADDR qPlus, GM_ADDR kPlus, GM_ADDR state, GM_ADDR a, GM_ADDR y,
    GM_ADDR d, GM_ADDR output)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1, 104 * 1024);
    pipe.InitBuffer(l0a, 8 * 1024);
    pipe.InitBuffer(l0b, 32 * 1024);
    pipe.InitBuffer(l0c, 32 * 1024);
    AscendC::GlobalTensor<bfloat16_t> qGm,kGm,hGm,aGm,yGm,outGm;
    AscendC::GlobalTensor<float> dGm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qPlus));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kPlus));
    hGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(state));
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(a));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y));
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(d));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output));
    auto base=l1.Get<bfloat16_t>();
    KdaForward::Arch22::Chunk32::LoadProjectFactor32(base,qGm);
    KdaForward::Arch22::Chunk32::LoadProjectFactor32(base[8192],kGm);
    KdaForward::Arch22::Chunk32::LoadProjectState128(base[16384],hGm);
    KdaForward::Arch22::Chunk32::LoadProjectFactor32(base[40960],yGm);
    AscendC::Nd2NzParams small{};
    small.ndNum=1;small.nValue=32;small.dValue=32;small.srcDValue=32;
    small.dstNzNStride=1;small.dstNzC0Stride=32;
    AscendC::DataCopy(base[49152],aGm,small);
    auto aa=l0a.Get<bfloat16_t>();
    auto bb=l0b.Get<bfloat16_t>();
    auto cc=l0c.Get<float>();
    KdaForward::Arch22::Chunk32::ProjectState32<false>(
        base[8192],base[16384],aa,bb,cc[4096],dGm);
    KdaForward::Arch22::Chunk32::ProjectState32<true>(
        base,base[16384],aa,bb,cc,dGm);
    KdaForward::Arch22::Chunk32::AccumulateOutput32(
        base[49152],base[40960],aa,bb,cc,outGm,512);
}
