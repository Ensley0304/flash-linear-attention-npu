// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "opdev/op_executor.h"

namespace l0op {
// selected=false means ordinary eligibility fallback. selected=true/nullptr is
// an actual launch-list failure and must propagate, rather than hiding an error.
const aclTensor* TryKdaChunkForwardNative(
    const aclTensor* q,const aclTensor* k,const aclTensor* v,const aclTensor* g,
    const aclTensor* beta,const aclTensor* aLog,const aclTensor* dtBias,
    const aclTensor* initialState,double scale,double lowerBound,const aclTensor* output,
    const aclTensor* finalState,const aclIntArray* cu,aclOpExecutor* executor,
    const char* layout,bool& selected);
} // namespace l0op
