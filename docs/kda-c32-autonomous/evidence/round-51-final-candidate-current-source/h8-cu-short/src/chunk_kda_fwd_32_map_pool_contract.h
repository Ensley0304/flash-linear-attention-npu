// Private four-slot rank-map layout. No public routing.
#pragma once
#include "chunk_kda_fwd_32_pc.h"
#ifndef KDA_MAP_POOL
#define KDA_MAP_POOL false
#endif
#ifndef KDA_MAP_VALUE_BANDS
#define KDA_MAP_VALUE_BANDS 1
#endif
namespace KdaForward::Arch22::Chunk32::RankPool {
constexpr uint32_t Bands=KDA_MAP_VALUE_BANDS;
static_assert(Bands==1 || Bands==2);
constexpr uint32_t B=180*KiB,W=244*KiB,U=252*KiB,NegK=268*KiB;
constexpr uint32_t SlotBytes=276*KiB,HeadBytes=PcSlots*(SlotBytes+PcMetadataBytes);
__aicore__ inline uint64_t Scratch(uint32_t h) {return uint64_t(h)*HeadBytes;}
__aicore__ inline uint64_t Flags(uint32_t h) {return Scratch(h)+uint64_t(h)*Bands*RecordBytes;}
__aicore__ inline uint64_t Identity(uint32_t h) {return Flags(h)+(9*32+12*128)*uint64_t(h)*Bands*2;}
__aicore__ inline uint64_t Workspace(uint32_t h) {return Identity(h)+32*KiB;}
__aicore__ inline uint32_t Input(uint32_t n) {return 6+((n/15)&1U);}
__aicore__ inline uint32_t UReady(uint32_t n) {return 8+((n/15)&1U);}
__aicore__ inline uint32_t BInput(uint32_t n) {return 10+((n/15)&1U);}
__aicore__ inline uint32_t BReady(uint32_t n) {return 12+((n/15)&1U);}
static_assert(B+64*KiB==W && W+8*KiB==U && U+16*KiB==NegK && NegK+8*KiB==SlotBytes);
}
