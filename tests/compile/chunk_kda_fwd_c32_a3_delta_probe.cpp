// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Isolated S6: Kres^T @ Y in one Cube launch.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_projection.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_delta.h"

extern "C" __global__ __cube__ void chunk_kda_fwd_c32_delta_probe(
    GM_ADDR kres, GM_ADDR y, GM_ADDR delta)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1, 16*1024);
    pipe.InitBuffer(l0a, 8*1024);
    pipe.InitBuffer(l0b, 8*1024);
    pipe.InitBuffer(l0c, 64*1024);
    AscendC::GlobalTensor<bfloat16_t> kGm,yGm;
    AscendC::GlobalTensor<float> dGm;
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kres));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y));
    dGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(delta));
    auto nz=l1.Get<bfloat16_t>();
    KdaForward::Arch22::Chunk32::LoadProjectFactor32(nz,kGm);
    KdaForward::Arch22::Chunk32::LoadProjectFactor32(nz[4096],yGm);
    KdaForward::Arch22::Chunk32::ComputeDelta32(
        nz,nz[4096],l0a.Get<bfloat16_t>(),l0b.Get<bfloat16_t>(),
        l0c.Get<float>(),dGm);
}
