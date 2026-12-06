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

inline Variant Select(uint64_t tokens,uint64_t heads,const int64_t* cu,size_t size)
{
    if ((tokens!=16384 && tokens!=131072) || (heads!=4 && heads!=8)) return Variant::None;
    bool dense=size==0;
    if (size==2 && cu!=nullptr && cu[0]==0 && cu[1]==static_cast<int64_t>(tokens)) dense=true;
    const bool varlen=size==4 && cu!=nullptr && cu[0]==0 &&
        cu[1]==static_cast<int64_t>(tokens/8) && cu[2]==static_cast<int64_t>(3*tokens/8) &&
        cu[3]==static_cast<int64_t>(tokens);
    if (!dense && !varlen) return Variant::None;
    if (heads==4) {
        if (dense) return tokens==16384 ? Variant::H4DenseShort : Variant::H4DenseLong;
        return tokens==16384 ? Variant::H4CuShort : Variant::H4CuLong;
    }
    if (dense) return Variant::H8Dense;
    return tokens==16384 ? Variant::H8CuShort : Variant::H8CuLong;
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
