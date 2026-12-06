// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "h010.h"
namespace FLC32V08_KdaForward::FLC32V08_Arch22::FLC32V08_Chunk32::FLC32V08_Repair {
constexpr uint32_t FactorBytes=29*KiB, Meta=28*KiB;
constexpr uint32_t MaxJobs=64, Groups=20, Checks=9, StateBytes=32*KiB;
struct Job { uint64_t head,begin,end,initialKind,previous,segment,group,reserved; };
struct Config {
    uint64_t heads,chunks,jobs,waves,hasInitial,exportState;
    Job job[MaxJobs];
};
constexpr uint64_t PrepareBytes=Groups*4*181*KiB+128+(9*32+12*128)*Groups*2;
constexpr uint64_t ScratchOffset=PrepareBytes;
constexpr uint64_t FinalOffset=ScratchOffset+Groups*RecordBytes;
constexpr uint64_t CheckOffset=FinalOffset+MaxJobs*64*KiB;
constexpr uint64_t DecisionOffset=CheckOffset+MaxJobs*Checks*StateBytes;
constexpr uint64_t WorkspaceBytes=DecisionOffset+Groups*384;
__aicore__ inline uint32_t Group() {
#if defined(__DAV_C220_VEC__)
    return AscendC::GetBlockIdx()/2;
#else
    return AscendC::GetBlockIdx();
#endif
}
__aicore__ inline uint32_t VReady(uint32_t j,uint32_t s) {return ((j*2+s)/15)&1U;}
__aicore__ inline uint32_t CReady(uint32_t j,uint32_t s) {return 2+(((j*2+s)/15)&1U);}
__aicore__ inline uint32_t HReady(uint32_t j) {return 4+((j/15)&1U);}
template<bool B> struct Bridge {using Type=float;};
template<> struct Bridge<true> {using Type=bfloat16_t;};
}
