// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>

// Candidate A3 C32 storage contract after the S0 exponent correction in
// docs/a3_c32_v2/design-errata.md. These are offsets, not a claim that the
// complete fused kernel fits or has passed synchronization validation.
namespace KdaForward::Arch22::Chunk32 {
constexpr uint32_t KiB = 1024;constexpr uint32_t Chunk = 32;
constexpr uint32_t KeyDim = 128;
constexpr uint32_t ValueDim = 128;
constexpr uint32_t GroupChunks = 4;

// PIPE_V issues in order, so a barrier between two vector instructions that
// only depend on each other through PIPE_V is conservative, not required.
// This switch is a private experiment: default keeps the original barriers.
#if defined(KDA_C32_NO_INTRAPIPE_BARRIER)
#define KDA_VS ((void)0)
#else
#define KDA_VS AscendC::PipeBarrier<PIPE_V>()
#endif

// Each value head owns two independently recycled GM records. Fields may be
// released separately after their last asynchronous consumer has finished.
constexpr uint32_t P = 0;
// Each P field is a full 32x128 BF16 matrix; AIV0/1 write adjacent 4 KiB
// token halves. The same ordering is used by the two fixed L1 generations.
constexpr uint32_t QscoreP = P;
constexpr uint32_t KscorePlusP = P + 8 * KiB;
constexpr uint32_t KscoreMinusP = P + 16 * KiB;
constexpr uint32_t QplusP = P + 24 * KiB;
constexpr uint32_t KplusP = P + 32 * KiB;
constexpr uint32_t KresP = P + 40 * KiB;
constexpr uint32_t PFieldBytes = 8 * KiB;
constexpr uint32_t PHalfBytes = PFieldBytes / 2;
constexpr uint32_t MA = 48 * KiB;
constexpr uint32_t Ccorr = 52 * KiB;
constexpr uint32_t Score = 60 * KiB;
constexpr uint32_t D = 68 * KiB;
constexpr uint32_t Delta = 84 * KiB;
constexpr uint32_t State = 148 * KiB;
constexpr uint32_t RecordBytes = 180 * KiB;
constexpr uint32_t RecordCount = 2;

constexpr uint32_t QscoreL1 = 0;
constexpr uint32_t KscorePlusL1 = 16 * KiB;
constexpr uint32_t KscoreMinusL1 = 32 * KiB;
constexpr uint32_t QplusL1 = 48 * KiB;
constexpr uint32_t KplusL1 = 64 * KiB;
constexpr uint32_t KresL1 = 80 * KiB;
constexpr uint32_t ML1 = 96 * KiB;
constexpr uint32_t AL1 = 100 * KiB;
constexpr uint32_t CcorrL1 = 104 * KiB;
constexpr uint32_t YL1 = 120 * KiB;
constexpr uint32_t StateL1 = 136 * KiB;
constexpr uint32_t L1Bytes = 200 * KiB;

constexpr uint32_t StateUb = 0;
constexpr uint32_t VUb = 32 * KiB;
constexpr uint32_t MetadataUb = 40 * KiB;
constexpr uint32_t WorkUb = 44 * KiB;
constexpr uint32_t WorkSlotBytes = 68 * KiB;
constexpr uint32_t WorkSlots = 2;
// 4 KiB extras slot for the cached Gather offset table. The hardware contract
// allows up to 192 KiB of UB; this uses 184 KiB. The table is chunk-invariant, so
// priming it once per task removes 32 scalar SetValue plus 32 vector Adds per
// chunk. KDA_C32_NO_CACHED_GATHER is the exact rollback and A/B switch.
#if defined(KDA_C32_NO_CACHED_GATHER)
#define KDA_C32_UB_EXTRA 0
#else
#define KDA_C32_UB_EXTRA (4 * KiB)
#define KDA_C32_CACHE_OFFSET (WorkUb + 136 * KiB)
#endif
constexpr uint32_t UbBytes = WorkUb + WorkSlots * WorkSlotBytes + KDA_C32_UB_EXTRA;

constexpr uint32_t E0L0C = 0;
constexpr uint32_t E1L0C = 16 * KiB;
constexpr uint32_t Short0L0C = 32 * KiB;
constexpr uint32_t Short1L0C = 48 * KiB;
constexpr uint32_t DeltaL0C = 64 * KiB;
constexpr uint32_t L0CBytes = 128 * KiB;

constexpr uint32_t Bank(uint32_t chunk) { return chunk & 1U; }
constexpr uint32_t S2Owner(uint32_t chunk) { return Bank(chunk); }
constexpr uint64_t RecordOffset(uint64_t valueHead, uint64_t chunk) {
    return (valueHead * RecordCount + Bank(static_cast<uint32_t>(chunk))) * RecordBytes;
}

static_assert(P + 48 * KiB == MA && MA + 4 * KiB == Ccorr);
static_assert(KresP + PFieldBytes == MA && PHalfBytes == 4 * KiB);
static_assert(Ccorr + 8 * KiB == Score && Score + 8 * KiB == D);
static_assert(D + 16 * KiB == Delta && Delta + 64 * KiB == State);
static_assert(State + 32 * KiB == RecordBytes);
static_assert(StateL1 + 2 * 32 * KiB == L1Bytes);
static_assert(UbBytes <= 192 * KiB);
static_assert(DeltaL0C + 64 * KiB == L0CBytes);
static_assert((RecordBytes & 255U) == 0);
} // namespace KdaForward::Arch22::Chunk32
