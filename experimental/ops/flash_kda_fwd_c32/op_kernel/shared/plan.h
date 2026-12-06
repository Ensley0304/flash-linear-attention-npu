// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstddef>
#include <cstdint>
#include "tail_layout.h"

namespace FlashKdaC32Plan {
enum class Variant : uint32_t {
    None=0, H4DenseShort, H4DenseLong, H4CuShort, H4CuLong,
    H8Dense, H8CuShort, H8CuLong,
    H4DenseTailShort, H4DenseTailLong, H4CuTailShort, H4CuTailLong,
    H8DenseTail, H8CuTailShort, H8CuTailLong
};

// Only raw shape/sequence metadata; the kernel produces all mathematical data.
struct Config {
    uint64_t heads, chunks, dual, hasInitial, exportState, sequences;
    int64_t cu[4];
};
static_assert(offsetof(Config,cu)==48 && sizeof(Config)==80);

// The first generalized range includes partial chunks. Actual token/byte
// indices stay below signed32; virtual cu chunks add at most two ceil blocks.
// Every epoch remains at most1024. T=0 is handled before native dispatch.
// Short/long policy starts at the preserved eight-model boundary; new-length
// measurements, not an additional shape whitelist, determine later changes.
constexpr uint64_t MinTokens=1,MaxTokens=131072,ShortMaxTokens=16384;

inline Variant Select(uint64_t tokens,uint64_t heads,const int64_t* cu,size_t size)
{
    if (tokens<MinTokens || tokens>MaxTokens || (heads!=4 && heads!=8)) return Variant::None;
    bool dense=size==0 && cu==nullptr;
    if (size==2 && cu!=nullptr && cu[0]==0 && cu[1]==static_cast<int64_t>(tokens)) dense=true;
    // CuSchedule/CuSplitSchedule map four/eight long streams and the two short
    // streams. Their exact Supported(a,b,n) contract is 0<a<b<=floor(n/2).
    // Aligned spans keep the exact old family; partial spans use virtual ceil
    // chunks plus real-token addressing in a distinct tail family.
    const bool three=size==4 && cu!=nullptr && cu[0]==0 &&
        cu[1]>0 && cu[1]<cu[2] && cu[2]<static_cast<int64_t>(tokens) &&
        cu[3]==static_cast<int64_t>(tokens);
    const bool varlen=three && FlashKdaC32Tail::Ceil32(cu[1])+FlashKdaC32Tail::Ceil32(cu[2]-cu[1])<=FlashKdaC32Tail::Ceil32(tokens-cu[2]);
    if (!dense && !varlen) return Variant::None;
    const bool tail=tokens%32!=0 || (varlen && (cu[1]%32!=0 || cu[2]%32!=0));
    if (heads==4) {
        if (tail) {
            if (dense) return tokens<=ShortMaxTokens ? Variant::H4DenseTailShort : Variant::H4DenseTailLong;
            return tokens<=ShortMaxTokens ? Variant::H4CuTailShort : Variant::H4CuTailLong;
        }
        if (dense) return tokens<=ShortMaxTokens ? Variant::H4DenseShort : Variant::H4DenseLong;
        return tokens<=ShortMaxTokens ? Variant::H4CuShort : Variant::H4CuLong;
    }
    if (dense) return tail ? Variant::H8DenseTail : Variant::H8Dense;
    if (tail) return tokens<=ShortMaxTokens ? Variant::H8CuTailShort : Variant::H8CuTailLong;
    return tokens<=ShortMaxTokens ? Variant::H8CuShort : Variant::H8CuLong;
}

inline uint64_t WorkspaceBytes(Variant variant)
{
    switch (variant) {
        case Variant::H4DenseShort: case Variant::H4DenseLong: return 7502336;
        case Variant::H4CuShort: case Variant::H4CuLong: return 10453760;
        case Variant::H8Dense: return 14969856;
        case Variant::H8CuShort: case Variant::H8CuLong: return 20880896;
        case Variant::H4DenseTailShort: case Variant::H4DenseTailLong: return FlashKdaC32Tail::Layout<4,1,7502336>::Bytes;
        case Variant::H4CuTailShort: case Variant::H4CuTailLong: return FlashKdaC32Tail::Layout<4,3,10453760>::Bytes;
        case Variant::H8DenseTail: return FlashKdaC32Tail::Layout<8,1,14969856>::Bytes;
        case Variant::H8CuTailShort: case Variant::H8CuTailLong: return FlashKdaC32Tail::Layout<8,3,20880896>::Bytes;
        default: return 0;
    }
}

inline bool MakeConfig(Variant variant,uint64_t tokens,uint64_t heads,
    const int64_t* cu,size_t size,Config& config)
{
    if (variant==Variant::None || Select(tokens,heads,cu,size)!=variant) return false;
    config={heads,FlashKdaC32Tail::Ceil32(tokens),0,0,0,size==4 ? 3U : 1U,{0,static_cast<int64_t>(tokens),0,0}};
    if (size==4) {
        config.chunks=0;
        for(size_t i=0;i<4;++i) config.cu[i]=cu[i];
        for(size_t i=0;i<3;++i) config.chunks+=FlashKdaC32Tail::Ceil32(cu[i+1]-cu[i]);
    }
    return true;
}
} // namespace FlashKdaC32Plan
