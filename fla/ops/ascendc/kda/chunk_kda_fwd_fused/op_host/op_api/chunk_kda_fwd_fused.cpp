/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include "log/log.h"
#include "chunk_kda_fwd_fused.h"
#include "chunk_kda_c32_native.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include <string>

// l0op::Exp 在 CANN libopapi.so 有导出符号，仓库 vendor 头未含 exp.h。
namespace l0op {
const aclTensor *Exp(const aclTensor *x, aclOpExecutor *executor);
}

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ChunkKdaFwdFused);

const aclTensor *KdaChunkForwardFused(
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *g,
    const aclTensor *beta, const aclTensor *aLog, const aclTensor *dtBias,
    const aclTensor *initialState, double scale, double lowerBound,
    const aclTensor *o, const aclTensor *finalState, const aclIntArray *cuSeqlens,
    aclOpExecutor *executor, const char *layout)
{
    L0_DFX(KdaChunkForwardFused, q, k, v, g, beta, aLog, dtBias, initialState,
           scale, lowerBound, o, finalState);

    bool nativeSelected=false;
    const auto* native=TryKdaChunkForwardNative(q,k,v,g,beta,aLog,dtBias,initialState,
        scale,lowerBound,o,finalState,cuSeqlens,executor,layout,nativeSelected);
    if(nativeSelected) return native;

    // Arch22 activates a_log inside S0; an L0 Exp would be a second launch
    // and would double exponentiate the gate factor. Preserve Arch35's
    // existing pre-exp input contract.
    const bool arch22 = op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_2201;
    const aclTensor *aLogInput = arch22 ? aLog : l0op::Exp(aLog, executor);
    if (aLogInput == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("KdaChunkForwardFused","a_log",
            "l0op::Exp returned nullptr; expected a valid pre-exp tensor for the existing A5 path");
        return nullptr;
    }
    const aclTensor *actualCuSeqlens = nullptr;
    if (cuSeqlens != nullptr) {
        actualCuSeqlens = executor->ConvertToTensor(cuSeqlens, DataType::DT_INT64);
        if (actualCuSeqlens == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("KdaChunkForwardFused","cu_seqlens",
                "ConvertToTensor returned nullptr; expected valid INT64 metadata");
            return nullptr;
        }
        const_cast<aclTensor *>(actualCuSeqlens)->SetStorageFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualCuSeqlens)->SetViewFormat(Format::FORMAT_ND);
        const_cast<aclTensor *>(actualCuSeqlens)->SetOriginalFormat(Format::FORMAT_ND);
    }

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ChunkKdaFwdFused,
        OP_INPUT(q, k, v, g, beta, aLogInput, dtBias, initialState, actualCuSeqlens),
        OP_OUTPUT(o, finalState),
        OP_ATTR(layout, scale, static_cast<float>(lowerBound)));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("KdaChunkForwardFused","ChunkKdaFwdFused",
            std::string("ADD_TO_LAUNCHER_LIST_AICORE status=")+std::to_string(ret)+
            "; expected ACLNN_SUCCESS=0; existing fused launch-list construction failed");
        return nullptr;
    }
    return o;
}

} // namespace l0op
