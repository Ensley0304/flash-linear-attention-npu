// Shared actual address contract for the private eight-slot Native pipeline.
#pragma once
#include <cstdint>
namespace FLC32V09_KdaForward::FLC32V09_Arch22::FLC32V09_Chunk32::FLC32V09_NativeSlots8Layout {
constexpr uint32_t Slots=8,FlagsPerHeadBand=7232;
__aicore__ inline uint64_t Free(uint32_t aiv,uint32_t slot,uint32_t index){return 2ULL*Slots*aiv*32+(uint64_t(slot)*aiv+index)*128;}
__aicore__ inline uint64_t Factor(uint32_t aiv,uint32_t slot,uint32_t index){return 2ULL*Slots*aiv*32+uint64_t(Slots)*aiv*128+uint64_t(aiv)*32+(uint64_t(slot)*aiv+index)*128;}
__aicore__ inline uint64_t Solve(uint32_t aiv,uint32_t slot,uint32_t index){return 2ULL*Slots*aiv*32+2ULL*Slots*aiv*128+uint64_t(aiv)*32+(uint64_t(slot)*aiv+index)*128;}
__aicore__ inline uint64_t FlagBytes(uint32_t aiv){return uint64_t(aiv)*(448ULL*Slots+32);}
}
