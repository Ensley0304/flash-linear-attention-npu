// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "register/op_def_registry.h"

namespace KdaC32Native {
inline void Define(ops::OpDef& definition)
{
    const std::initializer_list<ge::Format> nd={ge::FORMAT_ND};
    const std::initializer_list<ge::DataType> bf16={ge::DT_BF16};
    const std::initializer_list<ge::DataType> fp32={ge::DT_FLOAT};
    const std::initializer_list<ge::DataType> int64={ge::DT_INT64};
    for(const char* name : {"q","k","v"})
        definition.Input(name).ParamType(ops::REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
    for(const char* name : {"g","beta","a_log","dt_bias"})
        definition.Input(name).ParamType(ops::REQUIRED).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
    definition.Input("cu_seqlens").ParamType(ops::OPTIONAL).ValueDepend(ops::OPTIONAL)
        .DataType(int64).Format(nd).UnknownShapeFormat(nd);
    definition.Output("attn_out").ParamType(ops::REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
    ops::OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false).PrecisionReduceFlag(true)
        .ExtendCfgInfo("prebuildPattern.value","Opaque").ExtendCfgInfo("coreType.value","AiCore")
        .ExtendCfgInfo("aclnnSupport.value","support_aclnn");
    definition.AICore().AddConfig("ascend910_93",config);
}
} // namespace KdaC32Native
