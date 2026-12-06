// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "chunk_kda_fwd_32_repair_contract.h"
namespace KdaForward::Arch22::Chunk32::Cp {
using Repair::Config;
using Repair::Job;
using Repair::Group;
using Repair::VReady;
using Repair::CReady;
using Repair::HReady;
using Repair::Bridge;
constexpr uint32_t Groups=Repair::Groups,MaxJobs=Repair::MaxJobs;
constexpr uint32_t FactorBytes=Repair::FactorBytes,Meta=Repair::Meta,StateBytes=Repair::StateBytes;
constexpr uint64_t ScratchOffset=Repair::PrepareBytes;
constexpr uint64_t FOffset=ScratchOffset+Groups*RecordBytes;
constexpr uint64_t GOffset=FOffset+MaxJobs*StateBytes;
constexpr uint64_t SeedOffset=GOffset+MaxJobs*StateBytes;
constexpr uint64_t ProductOffset=SeedOffset+MaxJobs*StateBytes;
constexpr uint64_t FinalOffset=ProductOffset+8*65536;
constexpr uint64_t TraceOffset=FinalOffset+8*65536;
constexpr uint64_t WorkspaceBytes=TraceOffset+Groups*128;
__aicore__ inline uint64_t StateSlot(uint32_t head,uint32_t segment,uint32_t segments) {
    return uint64_t(head*segments+segment)*StateBytes;
}
}
