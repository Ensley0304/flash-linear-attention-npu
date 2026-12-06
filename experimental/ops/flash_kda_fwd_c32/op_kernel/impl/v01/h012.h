// Fixed owner parity for the original Native producer schedule.
#pragma once
#include <cstdint>
namespace FLC32V01_KdaForward::FLC32V01_Arch22::FLC32V01_Chunk32::FLC32V01_NativeOwnerHead {
__aicore__ inline uint32_t Head(uint32_t heads,uint32_t producers,uint32_t group,uint32_t lane){return (group+producers*lane)%heads;}
}
