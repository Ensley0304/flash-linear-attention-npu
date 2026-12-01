// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>

// Candidate A3 C32 storage contract. These are offsets, not a claim that the
// complete fused kernel fits or has passed synchronization validation.
namespace KdaForward::Arch22::Chunk32 {
constexpr uint32_t KiB = 1024;
constexpr uint32_t Chunk = 32;
constexpr uint32_t KeyDim = 128;
constexpr uint32_t ValueDim = 128;
constexpr uint32_t GroupChunks = 4;

// Each value head owns two independently recycled GM records. Fields may be
// released separately after their last asynchronous consumer has finished.
constexpr uint32_t P = 0;
constexpr uint32_t MA = 32 * KiB;
constexpr uint32_t Ccorr = 36 * KiB;
constexpr uint32_t Score = 44 * KiB;
constexpr uint32_t D = 52 * KiB;
constexpr uint32_t Delta = 68 * KiB;
constexpr uint32_t State = 132 * KiB;
constexpr uint32_t RecordBytes = 164 * KiB;
constexpr uint32_t RecordCount = 2;

constexpr uint32_t QplusL1 = 0;
constexpr uint32_t KplusL1 = 16 * KiB;
constexpr uint32_t KminusL1 = 32 * KiB;
constexpr uint32_t KresL1 = 48 * KiB;
constexpr uint32_t ML1 = 64 * KiB;
constexpr uint32_t AL1 = 68 * KiB;
constexpr uint32_t CcorrL1 = 72 * KiB;
constexpr uint32_t YL1 = 88 * KiB;
constexpr uint32_t StateL1 = 104 * KiB;
constexpr uint32_t L1Bytes = 168 * KiB;

constexpr uint32_t StateUb = 0;
constexpr uint32_t VUb = 32 * KiB;
constexpr uint32_t MetadataUb = 40 * KiB;
constexpr uint32_t WorkUb = 44 * KiB;
constexpr uint32_t WorkSlotBytes = 60 * KiB;
constexpr uint32_t WorkSlots = 2;
constexpr uint32_t UbBytes = WorkUb + WorkSlots * WorkSlotBytes;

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

static_assert(P + 32 * KiB == MA && MA + 4 * KiB == Ccorr);
static_assert(Ccorr + 8 * KiB == Score && Score + 8 * KiB == D);
static_assert(D + 16 * KiB == Delta && Delta + 64 * KiB == State);
static_assert(State + 32 * KiB == RecordBytes);
static_assert(StateL1 + 2 * 32 * KiB == L1Bytes);
static_assert(UbBytes == 164 * KiB && UbBytes <= 192 * KiB);
static_assert(DeltaL0C + 64 * KiB == L0CBytes);
static_assert((RecordBytes & 255U) == 0);
} // namespace KdaForward::Arch22::Chunk32
