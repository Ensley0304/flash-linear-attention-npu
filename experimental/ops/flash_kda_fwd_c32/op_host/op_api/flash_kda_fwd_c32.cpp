// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "flash_kda_fwd_c32.h"
#include "../flash_kda_fwd_c32_contract.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
using namespace op;
namespace l0op {
OP_TYPE_REGISTER(FlashKdaFwdC32);
aclnnStatus FlashKdaFwdC32(const aclTensor* q,const aclTensor* k,const aclTensor* v,
    const aclTensor* g,const aclTensor* beta,const aclTensor* aLog,const aclTensor* dt,
    const aclIntArray* cu,const aclIntArray* indices,const aclTensor* output,aclOpExecutor* executor)
{
    // Host-only metadata conversion is executor-owned; all numerical data stay on device.
    const auto* cuTensor=cu==nullptr ? nullptr:executor->ConvertToTensor(cu,DataType::DT_INT64);
    const auto* indexTensor=indices==nullptr ? nullptr:executor->ConvertToTensor(indices,DataType::DT_INT64);
    if((cu!=nullptr && cuTensor==nullptr) || (indices!=nullptr && indexTensor==nullptr))return ACLNN_ERR_INNER_NULLPTR;
    auto* out=const_cast<aclTensor*>(output);
    constexpr float scale=FlashKdaC32Contract::Scale,lower=-5.0F,epsilon=1e-6F;
    const char* layout="BSND";
    constexpr int64_t policy=FlashKdaC32Contract::PolicyIdentity;
    const aclTensor* initial=nullptr;
    auto status=INFER_SHAPE(FlashKdaFwdC32,
        OP_INPUT(q,k,v,g,beta,aLog,dt,initial,cuTensor,indexTensor),OP_OUTPUT(out),
        OP_ATTR(layout,scale,true,lower,true,false,epsilon,true,true,false,true,policy));
    if(status!=ACLNN_SUCCESS)return status;
    return ADD_TO_LAUNCHER_LIST_AICORE(FlashKdaFwdC32,
        OP_INPUT(q,k,v,g,beta,aLog,dt,initial,cuTensor,indexTensor),OP_OUTPUT(out),
        OP_ATTR(layout,scale,true,lower,true,false,epsilon,true,true,false,true,policy));
}
} // namespace l0op
