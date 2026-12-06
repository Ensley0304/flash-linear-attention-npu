// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_c32_tiling_processor.h"
#include "../../op_kernel/arch22/chunk_kda_fwd_32_core_plan.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace optiling {
inline KdaC32Core::Family CoreFamily(KdaC32Native::Variant variant)
{
    using V=KdaC32Native::Variant;using F=KdaC32Core::Family;
    switch(variant) {
        case V::H4DenseShort:case V::H4DenseLong:
        case V::H4DenseTailShort:case V::H4DenseTailLong:return F::H4Dense;
        case V::H4CuShort:case V::H4CuLong:
        case V::H4CuTailShort:case V::H4CuTailLong:return F::H4Cu;
        case V::H8Dense:case V::H8DenseTail:return F::H8Dense;
        default:return F::H8Cu;
    }
}
inline ge::graphStatus TilingKdaC32Core(gert::TilingContext* context,
    KdaC32Native::Variant variant,uint64_t& active)
{
    // The exact S1 shape/dtype/cu/workspace validator remains authoritative.
    // It writes the unchanged 80-byte prefix before the versioned CorePlan.
    if(TilingKdaC32Native(context,variant)!=ge::GRAPH_SUCCESS)return ge::GRAPH_FAILED;
    auto platform=platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    KdaC32Core::Capabilities caps{};
    caps.arch=platform.GetCurNpuArch()==NpuArch::DAV_2201 ? 2201:0;
    caps.aic=platform.GetCoreNumAic();caps.aiv=platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,caps.ub);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1,caps.l1);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A,caps.l0a);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B,caps.l0b);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C,caps.l0c);
    const auto attrs=context->GetAttrs();
    const auto requested=attrs==nullptr ? nullptr:attrs->GetInt(0);
    if(requested==nullptr || *requested<0) {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(),"requested_aic","missing/negative","0,20,24");
        return ge::GRAPH_FAILED;
    }
    KdaC32Core::Packet packet{};
    static_assert(sizeof(KdaC32Native::Config)==offsetof(KdaC32Core::Packet,plan));
    std::memcpy(&packet,context->GetRawTilingData()->GetData(),sizeof(KdaC32Native::Config));
    if(!KdaC32Core::Select(caps,CoreFamily(variant),uint64_t(*requested),packet.plan)) {
        const auto actual=std::string("requested=")+std::to_string(*requested)+
            ",arch="+std::to_string(caps.arch)+",aic="+std::to_string(caps.aic)+",aiv="+std::to_string(caps.aiv)+
            ",ub="+std::to_string(caps.ub)+",l1="+std::to_string(caps.l1)+",l0a="+std::to_string(caps.l0a)+
            ",l0b="+std::to_string(caps.l0b)+",l0c="+std::to_string(caps.l0c);
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(),"CorePlan capabilities/request",
            actual,"DAV_2201, registered20/24 with matching AIV and sufficient UB/L1/L0");
        return ge::GRAPH_FAILED;
    }
    if(context->GetRawTilingData()->GetCapacity()<sizeof(packet)) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(),"CorePlan tiling capacity");return ge::GRAPH_FAILED;
    }
    active=packet.plan.activeAic;context->SetBlockDim(active);
    std::memcpy(context->GetRawTilingData()->GetData(),&packet,sizeof(packet));
    context->GetRawTilingData()->SetDataSize(sizeof(packet));
    const char* audit=std::getenv("KDA_C32_CORE_AUDIT");
    if(audit!=nullptr && std::strcmp(audit,"1")==0) {
        std::fprintf(stderr,"KDA_CORE_PLAN v=%llu family=%llu actual_aic=%llu actual_aiv=%llu "
            "ub=%llu l1=%llu l0a=%llu l0b=%llu l0c=%llu active=%llu P=%llu C=%llu Vp=%llu Vc=%llu "
            "bands=%llu slots=%llu tasks=%llu bytes=%zu\n",
            (unsigned long long)packet.plan.version,(unsigned long long)packet.plan.family,
            (unsigned long long)caps.aic,(unsigned long long)caps.aiv,
            (unsigned long long)caps.ub,(unsigned long long)caps.l1,(unsigned long long)caps.l0a,
            (unsigned long long)caps.l0b,(unsigned long long)caps.l0c,
            (unsigned long long)active,(unsigned long long)packet.plan.scoreAic,
            (unsigned long long)packet.plan.consumerAic,(unsigned long long)packet.plan.prepareAiv,
            (unsigned long long)packet.plan.consumerAiv,(unsigned long long)packet.plan.valueBands,
            (unsigned long long)packet.plan.slots,(unsigned long long)packet.plan.logicalTasks,sizeof(packet));
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
