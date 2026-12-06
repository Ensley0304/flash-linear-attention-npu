// Actual dense H4 job and value-band mapping for all forty supply AIVs.
#pragma once
#include <cstdint>
namespace FLC32V08_KdaForward::FLC32V08_Arch22::FLC32V08_Chunk32::FLC32V08_NativeH4CubeSchedule {
constexpr uint32_t Heads=4,Supply=40;
struct Job {uint32_t head,chunk,task,local;};
__aicore__ inline Job Decode(uint32_t f){return Job{f%Heads,f/Heads,f%Heads,f/Heads};}
__aicore__ inline uint32_t Head(uint32_t consumer,uint32_t bands){return consumer/bands;}
__aicore__ inline uint32_t Band(uint32_t consumer,uint32_t bands){return consumer%bands;}
}
