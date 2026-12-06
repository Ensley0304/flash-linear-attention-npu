// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#include "log/log.h"
#include "chunk_kda_c32_native.h"
#include "../native/chunk_kda_c32_plan.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include <cstdlib>
#include <cstring>
#include <string>

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(KdaC32H4DenseShort);
OP_TYPE_REGISTER(KdaC32H4DenseLong);
OP_TYPE_REGISTER(KdaC32H4CuShort);
OP_TYPE_REGISTER(KdaC32H4CuLong);
OP_TYPE_REGISTER(KdaC32H8Dense);
OP_TYPE_REGISTER(KdaC32H8CuShort);
OP_TYPE_REGISTER(KdaC32H8CuLong);
OP_TYPE_REGISTER(KdaC32H4DenseShortTail);
OP_TYPE_REGISTER(KdaC32H4DenseLongTail);
OP_TYPE_REGISTER(KdaC32H4CuShortTail);
OP_TYPE_REGISTER(KdaC32H4CuLongTail);
OP_TYPE_REGISTER(KdaC32H8DenseTail);
OP_TYPE_REGISTER(KdaC32H8CuShortTail);
OP_TYPE_REGISTER(KdaC32H8CuLongTail);
OP_TYPE_REGISTER(KdaC32CoreH4DenseShort);
OP_TYPE_REGISTER(KdaC32CoreH4DenseLong);
OP_TYPE_REGISTER(KdaC32CoreH4CuShort);
OP_TYPE_REGISTER(KdaC32CoreH4CuLong);
OP_TYPE_REGISTER(KdaC32CoreH8Dense);
OP_TYPE_REGISTER(KdaC32CoreH8CuShort);
OP_TYPE_REGISTER(KdaC32CoreH8CuLong);
OP_TYPE_REGISTER(KdaC32CoreH4DenseShortTail);
OP_TYPE_REGISTER(KdaC32CoreH4DenseLongTail);
OP_TYPE_REGISTER(KdaC32CoreH4CuShortTail);
OP_TYPE_REGISTER(KdaC32CoreH4CuLongTail);
OP_TYPE_REGISTER(KdaC32CoreH8DenseTail);
OP_TYPE_REGISTER(KdaC32CoreH8CuShortTail);
OP_TYPE_REGISTER(KdaC32CoreH8CuLongTail);

const aclTensor* TryKdaChunkForwardNative(
    const aclTensor* q,const aclTensor* k,const aclTensor* v,const aclTensor* g,
    const aclTensor* beta,const aclTensor* aLog,const aclTensor* dtBias,
    const aclTensor* initialState,double scale,double lowerBound,const aclTensor* output,
    const aclTensor* finalState,const aclIntArray* cu,aclOpExecutor* executor,
    const char* layout,bool& selected)
{
    selected=false;
    const char* enabled=std::getenv("KDA_A3_C32_NATIVE");
    if(enabled!=nullptr && std::strcmp(enabled,"0")==0) return nullptr;
    if(op::GetCurrentPlatformInfo().GetCurNpuArch()!=NpuArch::DAV_2201 ||
       layout==nullptr || std::strcmp(layout,"TND")!=0 || initialState!=nullptr ||
       static_cast<float>(scale)!=0.08838834764831845F || static_cast<float>(lowerBound)!=-5.0F ||
       finalState==nullptr || finalState->GetViewShape().GetShapeSize()!=1) return nullptr;
    const aclTensor* inputs[]={q,k,v,g,beta,aLog,dtBias};
    for(size_t i=0;i<7;++i) {
        if(inputs[i]==nullptr || inputs[i]->GetDataType()!=(i<3 ? op::DataType::DT_BF16 : op::DataType::DT_FLOAT)) return nullptr;
    }
    const auto& shape=q->GetViewShape();
    if(shape.GetDimNum()!=3 || shape.GetDim(0)<=0 || shape.GetDim(1)<=0 || shape.GetDim(2)!=128) return nullptr;
    int64_t cuts[4]={};const size_t size=cu==nullptr ? 0 : cu->Size();
    if(size>4) return nullptr;
    for(size_t i=0;i<size;++i) cuts[i]=(*cu)[i];
    const auto variant=KdaC32Native::Select(shape.GetDim(0),shape.GetDim(1),size ? cuts : nullptr,size);
    if(variant==KdaC32Native::Variant::None) return nullptr;
    selected=true;
    L0_DFX(TryKdaChunkForwardNative,q,k,v,g,beta,aLog,dtBias,output);
    const aclTensor* cuTensor=nullptr;
    if(cu!=nullptr) {
        cuTensor=executor->ConvertToTensor(cu,op::DataType::DT_INT64);
        if(cuTensor==nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("KdaChunkForwardFused","cu_seqlens",
                "ConvertToTensor returned nullptr; expected a valid INT64 metadata tensor");
            return nullptr;
        }
        auto* tensor=const_cast<aclTensor*>(cuTensor);
        tensor->SetStorageFormat(op::Format::FORMAT_ND);tensor->SetViewFormat(op::Format::FORMAT_ND);tensor->SetOriginalFormat(op::Format::FORMAT_ND);
    }
    aclnnStatus status=ACLNN_ERR_INNER;
    const char* mode=std::getenv("KDA_C32_CORE_MODE");
    const bool frozen=mode!=nullptr && std::strcmp(mode,"frozen")==0;
    if(!frozen) {
        // An explicit attribute keeps the developer control in the SDK cache
        // identity. Host checks it against actual resources and capacities.
        int64_t requested=0;
        const char* hint=std::getenv("KDA_C32_ACTIVE_AIC");
        if(hint!=nullptr) {
            if(std::strcmp(hint,"20")==0)requested=20;
            else if(std::strcmp(hint,"24")==0)requested=24;
            else if(std::strcmp(hint,"0")!=0) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("KdaChunkForwardFused","KDA_C32_ACTIVE_AIC",
                    "expected0,20,24; invalid developer plan control");return nullptr;
            }
        }
#define KDA_CORE_LAUNCH(TYPE) do { \
    status=ADD_TO_LAUNCHER_LIST_AICORE(TYPE,OP_INPUT(q,k,v,g,beta,aLog,dtBias,cuTensor),OP_OUTPUT(output),OP_ATTR(requested)); \
    if(status!=ACLNN_SUCCESS) { \
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("KdaChunkForwardFused",#TYPE, \
            std::string("CorePlan launch-list status=")+std::to_string(status));return nullptr; \
    } \
} while(false)
        switch(variant) {
            case KdaC32Native::Variant::H4DenseShort:KDA_CORE_LAUNCH(KdaC32CoreH4DenseShort);break;
            case KdaC32Native::Variant::H4DenseLong:KDA_CORE_LAUNCH(KdaC32CoreH4DenseLong);break;
            case KdaC32Native::Variant::H4CuShort:KDA_CORE_LAUNCH(KdaC32CoreH4CuShort);break;
            case KdaC32Native::Variant::H4CuLong:KDA_CORE_LAUNCH(KdaC32CoreH4CuLong);break;
            case KdaC32Native::Variant::H8Dense:KDA_CORE_LAUNCH(KdaC32CoreH8Dense);break;
            case KdaC32Native::Variant::H8CuShort:KDA_CORE_LAUNCH(KdaC32CoreH8CuShort);break;
            case KdaC32Native::Variant::H8CuLong:KDA_CORE_LAUNCH(KdaC32CoreH8CuLong);break;
            case KdaC32Native::Variant::H4DenseTailShort:KDA_CORE_LAUNCH(KdaC32CoreH4DenseShortTail);break;
            case KdaC32Native::Variant::H4DenseTailLong:KDA_CORE_LAUNCH(KdaC32CoreH4DenseLongTail);break;
            case KdaC32Native::Variant::H4CuTailShort:KDA_CORE_LAUNCH(KdaC32CoreH4CuShortTail);break;
            case KdaC32Native::Variant::H4CuTailLong:KDA_CORE_LAUNCH(KdaC32CoreH4CuLongTail);break;
            case KdaC32Native::Variant::H8DenseTail:KDA_CORE_LAUNCH(KdaC32CoreH8DenseTail);break;
            case KdaC32Native::Variant::H8CuTailShort:KDA_CORE_LAUNCH(KdaC32CoreH8CuShortTail);break;
            case KdaC32Native::Variant::H8CuTailLong:KDA_CORE_LAUNCH(KdaC32CoreH8CuLongTail);break;
            default:return nullptr;
        }
#undef KDA_CORE_LAUNCH
        return output;
    }
#define KDA_NATIVE_LAUNCH(TYPE) do { \
    status=ADD_TO_LAUNCHER_LIST_AICORE(TYPE,OP_INPUT(q,k,v,g,beta,aLog,dtBias,cuTensor),OP_OUTPUT(output),OP_ATTR()); \
    if(status!=ACLNN_SUCCESS) { \
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("KdaChunkForwardFused",#TYPE, \
            std::string("ADD_TO_LAUNCHER_LIST_AICORE status=")+std::to_string(status)+ \
            "; expected ACLNN_SUCCESS=0; native launch-list construction failed"); \
        return nullptr; \
    } \
} while(false)
    switch(variant) {
        case KdaC32Native::Variant::H4DenseShort:
            KDA_NATIVE_LAUNCH(KdaC32H4DenseShort);break;
        case KdaC32Native::Variant::H4DenseLong:
            KDA_NATIVE_LAUNCH(KdaC32H4DenseLong);break;
        case KdaC32Native::Variant::H4CuShort:
            KDA_NATIVE_LAUNCH(KdaC32H4CuShort);break;
        case KdaC32Native::Variant::H4CuLong:
            KDA_NATIVE_LAUNCH(KdaC32H4CuLong);break;
        case KdaC32Native::Variant::H8Dense:
            KDA_NATIVE_LAUNCH(KdaC32H8Dense);break;
        case KdaC32Native::Variant::H8CuShort:
            KDA_NATIVE_LAUNCH(KdaC32H8CuShort);break;
        case KdaC32Native::Variant::H8CuLong:
            KDA_NATIVE_LAUNCH(KdaC32H8CuLong);break;
        case KdaC32Native::Variant::H4DenseTailShort:
            KDA_NATIVE_LAUNCH(KdaC32H4DenseShortTail);break;
        case KdaC32Native::Variant::H4DenseTailLong:
            KDA_NATIVE_LAUNCH(KdaC32H4DenseLongTail);break;
        case KdaC32Native::Variant::H4CuTailShort:
            KDA_NATIVE_LAUNCH(KdaC32H4CuShortTail);break;
        case KdaC32Native::Variant::H4CuTailLong:
            KDA_NATIVE_LAUNCH(KdaC32H4CuLongTail);break;
        case KdaC32Native::Variant::H8DenseTail:
            KDA_NATIVE_LAUNCH(KdaC32H8DenseTail);break;
        case KdaC32Native::Variant::H8CuTailShort:
            KDA_NATIVE_LAUNCH(KdaC32H8CuShortTail);break;
        case KdaC32Native::Variant::H8CuTailLong:
            KDA_NATIVE_LAUNCH(KdaC32H8CuLongTail);break;
        default:return nullptr;
    }
#undef KDA_NATIVE_LAUNCH
    return output;
}
} // namespace l0op
