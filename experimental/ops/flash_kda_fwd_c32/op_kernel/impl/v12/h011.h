// Host-checkable geometry used by the independent H8 dense CubeCorr pipeline.
#pragma once
#include <cstdint>
namespace FLC32V12_KdaForward::FLC32V12_Arch22::FLC32V12_Chunk32::FLC32V12_NativeH8CubeSchedule {
constexpr uint32_t Heads=8,Bands=2,Slots=8,Supply=40,Consumers=16,Producers=4;
constexpr uint32_t RecordBytes=180*1024,MetadataBytes=1024,FlagsPerHeadBand=7232;
constexpr uint64_t HeadBytes=Slots*(RecordBytes+MetadataBytes);
constexpr uint64_t ScratchBytes=Heads*Bands*RecordBytes;
constexpr uint64_t FlagsBytes=Heads*Bands*FlagsPerHeadBand;
constexpr uint64_t GammaFlagsBytes=Heads*Slots*128;
constexpr uint64_t WorkspaceBytes=Heads*HeadBytes+ScratchBytes+FlagsBytes+GammaFlagsBytes+34*1024;
struct Job {uint32_t head,chunk,task,local;};
__aicore__ inline Job Decode(uint32_t f){return Job{f%Heads,f/Heads,f%Heads,f/Heads};}
__aicore__ inline uint32_t Head(uint32_t consumer,uint32_t bands){return consumer/bands;}
__aicore__ inline uint32_t Band(uint32_t consumer,uint32_t bands){return consumer%bands;}
static_assert(Supply%Heads==0 && Supply/Heads<Slots);
static_assert(Consumers==Heads*Bands && Consumers+Producers==20);
static_assert(WorkspaceBytes==14969856);
}
