// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Compile-only DAV_2201 probe; never register or launch this kernel.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_norm.h"

extern "C" __global__ __aicore__ void chunk_kda_fwd_c32_norm_compile_probe(
    GM_ADDR input, GM_ADDR output)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 24 * 1024);
    auto raw = buffer.GetWithOffset<bfloat16_t>(2048, 0);
    auto normalized = buffer.GetWithOffset<float>(2048, 4096);
    auto squares = buffer.GetWithOffset<float>(2048, 12288);
    auto rstd = buffer.GetWithOffset<float>(64, 20480);
    auto ones = buffer.GetWithOffset<float>(64, 20736);
    auto blocks = buffer.GetWithOffset<float>(128, 20992);
    AscendC::GlobalTensor<bfloat16_t> inGm;
    AscendC::GlobalTensor<float> outGm;
    inGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(input));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
    AscendC::DataCopy(raw, inGm, 2048);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    KdaForward::Arch22::Chunk32::NormalizeQkRows16(
        normalized, raw, squares, rstd, ones, blocks, 1.0e-6F);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(outGm, normalized, 2048);
}
