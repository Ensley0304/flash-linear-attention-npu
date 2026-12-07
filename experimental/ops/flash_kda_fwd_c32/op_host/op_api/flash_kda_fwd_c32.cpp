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
    // Own descriptor views: do not normalize caller metadata in place. InferShape
    // consumes logical shapes; restore the true physical extent before launch.
    const aclTensor* originals[]={q,k,v,g,beta,aLog,dt,output};
    aclTensor* views[8]={};
    for(size_t i=0;i<8;++i) {
        const auto* source=originals[i];
        views[i]=executor->CreateView(source,source->GetViewShape(),source->GetStorageShape(),
            source->GetViewStrides(),source->GetViewOffset());
        if(views[i]==nullptr)return ACLNN_ERR_INNER_NULLPTR;
        // CreateView validates offset against the real allocation first. The
        // following temporary metadata are only for shape inference; no data
        // are read until the exact storage extent/offset are restored below.
        views[i]->SetStorageShape(source->GetViewShape());
        views[i]->SetViewOffset(0);
        views[i]->SetOriginalShape(source->GetViewShape());
        views[i]->SetStorageFormat(Format::FORMAT_ND);
        views[i]->SetViewFormat(Format::FORMAT_ND);
        views[i]->SetOriginalFormat(Format::FORMAT_ND);
    }
    q=views[0];k=views[1];v=views[2];g=views[3];beta=views[4];aLog=views[5];dt=views[6];
    auto* out=views[7];
    constexpr float scale=FlashKdaC32Contract::Scale,lower=-5.0F,epsilon=1e-6F;
    const char* layout="BSND";
    constexpr int64_t policy=FlashKdaC32Contract::PolicyIdentity;
    const aclTensor* initial=nullptr;
    auto status=INFER_SHAPE(FlashKdaFwdC32,
        OP_INPUT(q,k,v,g,beta,aLog,dt,initial,cuTensor,indexTensor),OP_OUTPUT(out),
        OP_ATTR(layout,scale,true,lower,true,false,epsilon,true,true,false,true,policy));
    if(status!=ACLNN_SUCCESS)return status;
    for(size_t i=0;i<8;++i) {
        const auto* source=originals[i];
        views[i]->SetViewShape(source->GetViewShape());
        views[i]->SetViewStrides(source->GetViewStrides());
        views[i]->SetViewOffset(source->GetViewOffset());
        views[i]->SetStorageShape(source->GetStorageShape());
        views[i]->SetOriginalShape(source->GetViewShape());
    }
    return ADD_TO_LAUNCHER_LIST_AICORE(FlashKdaFwdC32,
        OP_INPUT(q,k,v,g,beta,aLog,dt,initial,cuTensor,indexTensor),OP_OUTPUT(out),
        OP_ATTR(layout,scale,true,lower,true,false,epsilon,true,true,false,true,policy));
}
} // namespace l0op
