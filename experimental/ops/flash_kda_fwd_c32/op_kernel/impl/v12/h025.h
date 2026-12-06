// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cstdint>
namespace FLC32V12_KdaC32Tail {
constexpr uint64_t Ceil32(uint64_t n) {return n/32+(n%32!=0);}
constexpr uint64_t Align512(uint64_t n) {return (n+511)/512*512;}
// Pure layout shared by host sizing, device accesses and CPU bounds checks.
template<uint64_t Heads,uint64_t Sequences,uint64_t BaseBytes> struct Layout {
    static constexpr uint64_t H=Heads,S=Sequences;
    static_assert((Heads==4 || Heads==8) && (Sequences==1 || Sequences==3));
    static constexpr uint64_t Meta=Align512(BaseBytes),MetaBytes=1024;
    static constexpr uint64_t Q=0,K=8192*Heads,V=2*8192*Heads;
    static constexpr uint64_t G=3*8192*Heads,Beta=G+16384*Heads;
    static constexpr uint64_t Output=Beta+128*Heads,SequenceBytes=Output+8192*Heads;
    static constexpr uint64_t Sequence(uint64_t s) {return Meta+MetaBytes+s*SequenceBytes;}
    static constexpr uint64_t Bytes=Sequence(Sequences);
    static_assert(Meta%512==0 && SequenceBytes==49280*Heads && SequenceBytes%512==0);
};
} // namespace FLC32V12_KdaC32Tail
