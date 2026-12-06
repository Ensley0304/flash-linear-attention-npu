// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstddef>
#include <cstdint>

namespace KdaC32Native {
enum class Variant : uint32_t {
    None=0, H4DenseShort, H4DenseLong, H4CuShort, H4CuLong,
    H8Dense, H8CuShort, H8CuLong
};

// Only raw shape/sequence metadata; the kernel produces all mathematical data.
struct Config {
    uint64_t heads, chunks, dual, hasInitial, exportState, sequences;
    int64_t cu[4];
};
static_assert(offsetof(Config,cu)==48 && sizeof(Config)==80);

// The first generalized range keeps every token/byte/job index well below
// signed32 and every epoch at most 1024. Larger legal requests use the C64 path.
// Short/long policy starts at the preserved eight-model boundary; new-length
// measurements, not an additional shape whitelist, determine later changes.
constexpr uint64_t MinTokens=32,MaxTokens=131072,ShortMaxTokens=16384;

inline Variant Select(uint64_t tokens,uint64_t heads,const int64_t* cu,size_t size)
{
    if (tokens<MinTokens || tokens>MaxTokens || tokens%32 || (heads!=4 && heads!=8)) return Variant::None;
    bool dense=size==0 && cu==nullptr;
    if (size==2 && cu!=nullptr && cu[0]==0 && cu[1]==static_cast<int64_t>(tokens)) dense=true;
    // CuSchedule/CuSplitSchedule map four/eight long streams and the two short
    // streams. Their exact Supported(a,b,n) contract is 0<a<b<=floor(n/2).
    // Each boundary must be an entire chunk; total-T alignment is insufficient.
    const bool varlen=size==4 && cu!=nullptr && cu[0]==0 &&
        cu[1]>0 && cu[1]<cu[2] && cu[2]<=static_cast<int64_t>(tokens/2) &&
        cu[1]%32==0 && cu[2]%32==0 && cu[3]==static_cast<int64_t>(tokens);
    if (!dense && !varlen) return Variant::None;
    if (heads==4) {
        if (dense) return tokens<=ShortMaxTokens ? Variant::H4DenseShort : Variant::H4DenseLong;
        return tokens<=ShortMaxTokens ? Variant::H4CuShort : Variant::H4CuLong;
    }
    if (dense) return Variant::H8Dense;
    return tokens<=ShortMaxTokens ? Variant::H8CuShort : Variant::H8CuLong;
}

inline uint64_t WorkspaceBytes(Variant variant)
{
    switch (variant) {
        case Variant::H4DenseShort: case Variant::H4DenseLong: return 7502336;
        case Variant::H4CuShort: case Variant::H4CuLong: return 10453760;
        case Variant::H8Dense: return 14969856;
        case Variant::H8CuShort: case Variant::H8CuLong: return 20880896;
        default: return 0;
    }
}

inline bool MakeConfig(Variant variant,uint64_t tokens,uint64_t heads,
    const int64_t* cu,size_t size,Config& config)
{
    if (variant==Variant::None || Select(tokens,heads,cu,size)!=variant) return false;
    config={heads,tokens/32,0,0,0,size==4 ? 3U : 1U,{0,static_cast<int64_t>(tokens),0,0}};
    if (size==4) for(size_t i=0;i<4;++i) config.cu[i]=cu[i];
    return true;
}
} // namespace KdaC32Native
