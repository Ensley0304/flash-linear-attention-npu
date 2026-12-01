// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Compile-only DAV_2201 probe; never register or launch this kernel.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_inverse.h"

extern "C" __global__ __aicore__ void chunk_kda_fwd_c32_inverse_compile_probe(
    GM_ADDR output, GM_ADDR negative_lower)
{
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 16 * 1024);
    auto inverse = buffer.GetWithOffset<float>(1024, 0);
    auto negativeLower = buffer.GetWithOffset<float>(1024, 4096);
    auto broadcast = buffer.GetWithOffset<float>(256, 8192);
    auto rowCopy = buffer.GetWithOffset<float>(32, 9216);
    AscendC::GlobalTensor<float> src;
    AscendC::GlobalTensor<float> dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(negative_lower));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output));
    AscendC::DataCopy(negativeLower, src, 1024);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Duplicate(inverse, 0.0F, 1024);
    // Deliberately omit identity initialization: this probe validates API
    // compilation only; it is not a numerical test kernel.
    KdaForward::Arch22::Chunk32::InvertUnitLower32(
        inverse, negativeLower, broadcast, rowCopy);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::DataCopy(dst, inverse, 1024);
}
