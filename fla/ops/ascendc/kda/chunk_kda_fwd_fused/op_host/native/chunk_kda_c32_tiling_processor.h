// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_c32_plan.h"
#include "chunk_kda_c32_tiling_data.h"
#include <register/op_impl_registry.h>
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "graph/utils/type_utils.h"
#include <string>

namespace optiling {
inline ge::graphStatus TilingKdaC32Native(gert::TilingContext* context,KdaC32Native::Variant variant)
{
    using KdaC32Native::Config;
    const auto platform=platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    if (platform.GetCurNpuArch()!=NpuArch::DAV_2201 || platform.GetCoreNumAic()<20 || platform.GetCoreNumAiv()<40) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(),"platform","incompatible","DAV_2201 with at least20 AIC/40 AIV");
        return ge::GRAPH_FAILED;
    }
    const char* names[]={"q","k","v","g","beta","a_log","dt_bias"};
    for(size_t i=0;i<7;++i) {
        if (context->GetInputDesc(i)==nullptr || context->GetInputShape(i)==nullptr) {
            OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(),names[i]);return ge::GRAPH_FAILED;
        }
        const auto expected=i<3 ? ge::DT_BF16 : ge::DT_FLOAT;
        if (context->GetInputDesc(i)->GetDataType()!=expected) {
            OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(),names[i],
                ge::TypeUtils::DataTypeToSerialString(context->GetInputDesc(i)->GetDataType()),i<3 ? "BF16" : "FP32");
            return ge::GRAPH_FAILED;
        }
    }
    const auto q=context->GetInputShape(0)->GetStorageShape();
    if(q.GetDimNum()!=3 || q.GetDim(0)<=0 || q.GetDim(1)<=0 || q.GetDim(2)!=128) {
        OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(),"q","invalid TND","[T,H,128], positive T,H4/8; partial chunks supported by tail variants");return ge::GRAPH_FAILED;
    }
    const uint64_t tokens=q.GetDim(0),heads=q.GetDim(1);
    if(context->GetOutputDesc(0)==nullptr || context->GetOutputShape(0)==nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(),"attn_out");return ge::GRAPH_FAILED;
    }
    if(context->GetOutputDesc(0)->GetDataType()!=ge::DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(),"attn_out",
            ge::TypeUtils::DataTypeToSerialString(context->GetOutputDesc(0)->GetDataType()),"BF16");return ge::GRAPH_FAILED;
    }
    if(context->GetOutputShape(0)->GetStorageShape()!=q) {
        OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(),"attn_out","different from q","[T,H,128] equal to q");return ge::GRAPH_FAILED;
    }
    for(size_t i=1;i<7;++i) {
        const auto shape=context->GetInputShape(i)->GetStorageShape();
        const bool ok=i<4 ? shape==q : i==4 ? shape.GetDimNum()==2 && shape.GetDim(0)==q.GetDim(0) && shape.GetDim(1)==q.GetDim(1) :
            shape.GetDimNum()==1 && shape.GetDim(0)==static_cast<int64_t>(i==5 ? heads : heads*128);
        if(!ok) {OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(),names[i],"mismatch","matching TND q; beta[T,H],a_log[H],dt_bias[H*128]");return ge::GRAPH_FAILED;}
    }
    const auto cuTensor=context->GetOptionalInputTensor(7);
    const int64_t* cu=nullptr;size_t size=0;
    if(cuTensor!=nullptr) {
        const auto shape=cuTensor->GetStorageShape();
        if(shape.GetDimNum()!=1 || (shape.GetDim(0)!=2 && shape.GetDim(0)!=4)) {
            OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(),"cu_seqlens","mismatch","[2] or [4]");return ge::GRAPH_FAILED;
        }
        cu=cuTensor->GetData<int64_t>();size=shape.GetDim(0);
        if(cu==nullptr) {OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(),"cu_seqlens host values");return ge::GRAPH_FAILED;}
    }
    Config config{};
    if(!KdaC32Native::MakeConfig(variant,tokens,heads,cu,size,config)) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(),"native configuration","shape/cu differs","matching dense/three-sequence capability and whole/tail family");return ge::GRAPH_FAILED;
    }
    KdaC32NativeTilingData tiling;
    tiling.set_heads(config.heads);tiling.set_chunks(config.chunks);tiling.set_dual(0);
    tiling.set_hasInitial(0);tiling.set_exportState(0);tiling.set_sequences(config.sequences);tiling.set_cu(config.cu);
    auto* workspace=context->GetWorkspaceSizes(1);
    if(workspace==nullptr || context->GetRawTilingData()->GetCapacity()<tiling.GetDataSize()) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(),"workspace/tiling capacity");return ge::GRAPH_FAILED;
    }
    workspace[0]=platform.GetLibApiWorkSpaceSize()+KdaC32Native::WorkspaceBytes(variant);
    context->SetBlockDim(20);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
inline ge::graphStatus ParseKdaC32Native(gert::TilingParseContext*) {return ge::GRAPH_SUCCESS;}
} // namespace optiling
