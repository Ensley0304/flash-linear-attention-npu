// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstddef>
#include <cstdint>

// Shared by Host, device specializations and the independent CPU protocol test.
// Logical tasks/slots are independent of physical workers.
namespace FLC32V02_KdaC32Core {
enum class Family : uint64_t { H4Dense=1,H8Dense=2,H4Cu=3,H8Cu=4 };
constexpr uint64_t Version=1;
// chunk_kda_fwd_32_layout.h: UbBytes=180KiB; packed gamma adds8KiB;
// dense gate-preindex adds128B. Compare live allocation to available capacity,
// not a nominal192KiB (the actual A3 query reports196352B, not196608B).
constexpr uint64_t RequiredUb=180*1024+8*1024+128;
struct Capabilities {
    uint64_t arch,aic,aiv,ub,l1,l0a,l0b,l0c;
};
struct Plan {
    uint64_t version,family,activeAic,scoreAic,consumerAic,prepareAiv,
        consumerAiv,valueBands,slots,logicalTasks,layoutId;
};
struct Packet {
    uint64_t heads,chunks,dual,hasInitial,exportState,sequences;
    int64_t cu[4];
    Plan plan;
};
static_assert(sizeof(Plan)==88 && sizeof(Packet)==168 &&
    offsetof(Packet,cu)==48 && offsetof(Packet,plan)==80);

constexpr Plan Geometry(Family family,uint64_t active)
{
    const bool dense=family==Family::H4Dense || family==Family::H8Dense;
    const uint64_t heads=family==Family::H4Dense || family==Family::H4Cu ? 4:8;
    const uint64_t consumers=2*heads,producers=active-consumers;
    return {Version,uint64_t(family),active,producers,consumers,
        family==Family::H4Cu ? 2*producers:2*active,
        family==Family::H4Cu ? 2*consumers:0,dense?2U:1U,dense?8U:4U,
        dense?heads:3*heads,uint64_t(family)};
}
constexpr bool SupportedFamily(Family family) {
    return uint64_t(family)>=1 && uint64_t(family)<=4;
}
constexpr bool Fits(const Capabilities& c,uint64_t active)
{
    // Live peak includes packed gamma and128B gate-preindex scratch.
    // Zero/unknown capacities fail closed; ACL's UB=0 is not a capacity proof.
    return c.arch==2201 && (active==20 || active==24) && active<=c.aic &&
        2*active<=c.aiv && c.ub>=RequiredUb && c.l1>=200*1024 &&
        c.l0a>=64*1024 && c.l0b>=56*1024 && c.l0c>=128*1024;
}
inline bool Select(const Capabilities& c,Family family,uint64_t requested,Plan& plan)
{
    // No measured 24-worker policy yet. Resource availability alone never
    // promotes an unmeasured H/T combination. 24 is an explicit dev control.
    const uint64_t active=requested==0 ? 20:requested;
    if(!SupportedFamily(family) || !Fits(c,active))return false;
    plan=Geometry(family,active);return true;
}
template<Family F,uint32_t Active> struct StaticPlan {
    static_assert(SupportedFamily(F) && (Active==20 || Active==24));
    static constexpr auto Value=Geometry(F,Active);
    static constexpr uint32_t Producers=Value.scoreAic,Consumers=Value.consumerAic,
        Supply=Value.prepareAiv,Slots=Value.slots,Bands=Value.valueBands,
        Tasks=Value.logicalTasks;
    static_assert(Producers+Consumers==Active &&
        Value.prepareAiv+Value.consumerAiv==2*Active);
};
} // namespace FLC32V02_KdaC32Core
