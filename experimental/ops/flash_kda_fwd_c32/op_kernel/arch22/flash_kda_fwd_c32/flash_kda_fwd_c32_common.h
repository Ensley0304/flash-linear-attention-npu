// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
// Shared Host metadata and per-configuration device contracts.
// Host sees only standard C++ declarations; no AscendC device dependency.
#ifndef FLASH_KDA_C32_HOST_CONTRACT_H
#define FLASH_KDA_C32_HOST_CONTRACT_H
#include <cstddef>
#include <cstdint>

// ==========================================================================
// Host/kernel tail layout contract
// ==========================================================================
// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause
namespace FlashKdaC32Tail {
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
} // namespace FlashKdaC32Tail


// ==========================================================================
// Host/kernel core plan contract
// ==========================================================================
// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause

// Shared by Host, device specializations and the independent CPU protocol test.
// Logical tasks/slots are independent of physical workers.
namespace FlashKdaC32Core {
enum class Family : uint64_t { H4Dense=1,H8Dense=2,H4Cu=3,H8Cu=4 };
constexpr uint64_t Version=1;
// Base UB layout: UbBytes=180KiB; packed gamma adds8KiB;
// dense gate-preindex adds128B. Compare live allocation to available capacity,
// not a nominal192KiB (the actual A3 query reports196352B, not196608B).
constexpr uint64_t RequiredUb=180*1024+8*1024+128;
struct Capabilities {
    uint64_t arch,aic,aiv,ub,l1,l0a,l0b,l0c;
};
struct Plan {
    uint64_t version,family,activeAic,scoreAic,consumerAic,prepareAiv,
        consumerAiv,valueBands,slots,logicalTasks,layoutId;
};
struct StateIO {uint64_t version,valueFirst,seedOffset,finalOffset;};
// Endpoint + packet ABI revision; the persistent numerical state is still BF16.
constexpr uint64_t StateIOVersion=3;
// Private D0 build only: no attention/performance acceptance is implied.
constexpr uint32_t PersistentDevelopmentStage=2;
constexpr bool PersistentDiagnosticTrace=false;
struct Packet {
    uint64_t heads,chunks,dual,hasInitial,exportState,sequences;
    int64_t cu[4];
    Plan plan;
    FlashKdaC32Core::StateIO state;
    uint64_t lowerBits,roundsOffset,metadataVersion,tokenBegin,countsOffset;
};
static_assert(sizeof(Plan)==88 && sizeof(Packet)==240 &&
    offsetof(Packet,cu)==48 && offsetof(Packet,plan)==80 && offsetof(Packet,state)==168 && offsetof(Packet,lowerBits)==200 && offsetof(Packet,countsOffset)==232);

constexpr Plan Geometry(Family family,uint64_t active)
{
    const bool dense=family==Family::H4Dense || family==Family::H8Dense;
    const uint64_t heads=family==Family::H4Dense || family==Family::H4Cu ? 4:8;
    const uint64_t consumers=2*heads,producers=active-consumers;
    const uint64_t slots=family==Family::H4Dense ? 16U:(dense?8U:4U);
    return {Version,uint64_t(family),active,producers,consumers,
        family==Family::H4Cu ? 2*producers:2*active,
        family==Family::H4Cu ? 2*consumers:0,dense?2U:1U,slots,
        dense?heads:3*heads,uint64_t(family)};
}
constexpr bool SupportedFamily(Family family) {
    return uint64_t(family)>=1 && uint64_t(family)<=4;
}
constexpr bool Fits(const Capabilities& c,uint64_t active)
{
    // Live peak includes packed gamma and128B gate-preindex scratch.
    // Zero/unknown capacities fail closed; ACL's UB=0 is not a capacity proof.
    return c.arch==2201 && (active==20 || active==24) && active<=c.aic &&
        2*active<=c.aiv && c.ub>=RequiredUb && c.l1>=200*1024 &&
        c.l0a>=64*1024 && c.l0b>=56*1024 && c.l0c>=128*1024;
}
inline bool Select(const Capabilities& c,Family family,uint64_t requested,Plan& plan)
{
    // No measured 24-worker policy yet. Resource availability alone never
    // promotes an unmeasured H/T combination. 24 is an explicit dev control.
    const uint64_t active=requested==0 ? 20:requested;
    if(!SupportedFamily(family) || !Fits(c,active))return false;
    plan=Geometry(family,active);return true;
}
template<Family F,uint32_t Active> struct StaticPlan {
    static_assert(SupportedFamily(F) && (Active==20 || Active==24));
    static constexpr auto Value=Geometry(F,Active);
    static constexpr uint32_t Producers=Value.scoreAic,Consumers=Value.consumerAic,
        Supply=Value.prepareAiv,Slots=Value.slots,Bands=Value.valueBands,
        Tasks=Value.logicalTasks;
    static_assert(Producers+Consumers==Active &&
        Value.prepareAiv+Value.consumerAiv==2*Active);
};
} // namespace FlashKdaC32Core


// ==========================================================================
// Host/kernel plan contract
// ==========================================================================
// Copyright (c) 2026. SPDX-License-Identifier: BSD-3-Clause

namespace FlashKdaC32Plan {
enum class Variant : uint32_t {
    None=0, H4DenseShort, H4DenseLong, H4CuShort, H4CuLong,
    H8Dense, H8CuShort, H8CuLong,
    H4DenseTailShort, H4DenseTailLong, H4CuTailShort, H4CuTailLong,
    H8DenseTail, H8CuTailShort, H8CuTailLong, H4General, H8General,
    H4Persistent, H8Persistent
};

// Only raw shape/sequence metadata; the kernel produces all mathematical data.
struct Config {
    uint64_t heads, chunks, dual, hasInitial, exportState, sequences;
    int64_t cu[4];
};
static_assert(offsetof(Config,cu)==48 && sizeof(Config)==80);

// The first generalized range includes partial chunks. Actual token/byte
// indices stay below signed32; virtual cu chunks add at most two ceil blocks.
// Persistent per-owner epochs are at most16384. T=0 is rejected before native dispatch.
// Short/long policy starts at the preserved eight-model boundary; new-length
// measurements, not an additional shape whitelist, determine later changes.
constexpr uint64_t MinTokens=1,MaxTokens=131072,ShortMaxTokens=16384;

inline Variant Select(uint64_t tokens,uint64_t heads,const int64_t* cu,size_t size)
{
    if (tokens<MinTokens || tokens>MaxTokens || (heads!=4 && heads!=8)) return Variant::None;
    // Capability validation is independent of the specialized three-stream
    // optimization. Every sequence is nonempty; total ceil chunks <= T.
    if(size!=0) {
        if(cu==nullptr || size<2 || size>tokens+1 || cu[0]!=0 || cu[size-1]!=int64_t(tokens))return Variant::None;
        for(size_t i=1;i<size;++i)if(cu[i]<=cu[i-1])return Variant::None;
    } else if(cu!=nullptr)return Variant::None;
    bool dense=size==0 && cu==nullptr;
    if (size==2 && cu!=nullptr && cu[0]==0 && cu[1]==static_cast<int64_t>(tokens)) dense=true;
    // Route all multi-sequence varlen workloads (including 3-sequence spans)
    // to the CubeCorr V64 Persistent pipeline with LPT 2-stripe balancing.
    if (!dense) return heads==4 ? Variant::H4Persistent:Variant::H8Persistent;
    const bool tail=tokens%32!=0;
    if (heads==4) {
        if (tail) return tokens<=ShortMaxTokens ? Variant::H4DenseTailShort : Variant::H4DenseTailLong;
        return tokens<=ShortMaxTokens ? Variant::H4DenseShort : Variant::H4DenseLong;
    }
    return tail ? Variant::H8DenseTail : Variant::H8Dense;
}

inline uint64_t WorkspaceBytes(Variant variant)
{
    switch (variant) {
        case Variant::H4DenseShort: case Variant::H4DenseLong: return 13494784;
        case Variant::H4CuShort: case Variant::H4CuLong: return 10453760;
        case Variant::H8Dense: return 14969856;
        case Variant::H8CuShort: case Variant::H8CuLong: return 20880896;
        case Variant::H4General:
        case Variant::H4DenseTailShort: case Variant::H4DenseTailLong: return FlashKdaC32Tail::Layout<4,1,13494784>::Bytes;
        case Variant::H4CuTailShort: case Variant::H4CuTailLong: return FlashKdaC32Tail::Layout<4,3,10453760>::Bytes;
        case Variant::H4Persistent:case Variant::H8Persistent:return 14969856+512;
        case Variant::H8General:
        case Variant::H8DenseTail: return FlashKdaC32Tail::Layout<8,1,14969856>::Bytes;
        case Variant::H8CuTailShort: case Variant::H8CuTailLong: return FlashKdaC32Tail::Layout<8,3,20880896>::Bytes;
        default: return 0;
    }
}

inline bool MakeConfig(Variant variant,uint64_t tokens,uint64_t heads,
    const int64_t* cu,size_t size,Config& config)
{
    if (variant==Variant::None || Select(tokens,heads,cu,size)!=variant) return false;
    config={heads,FlashKdaC32Tail::Ceil32(tokens),0,0,0,size ? size-1:1,{0,static_cast<int64_t>(tokens),0,0}};
    if(size) {
        config.chunks=0;
        for(size_t i=0;i+1<size;++i)config.chunks+=FlashKdaC32Tail::Ceil32(uint64_t(cu[i+1]-cu[i]));
        if(size==4 && variant!=Variant::H4General && variant!=Variant::H8General &&
           variant!=Variant::H4Persistent && variant!=Variant::H8Persistent)
            for(size_t i=0;i<4;++i)config.cu[i]=cu[i];
    }
    return true;
}
} // namespace FlashKdaC32Plan

#endif // FLASH_KDA_C32_HOST_CONTRACT_H

#if defined(FLASH_KDA_C32_ROUTE)

// ==========================================================================
// Layout
// ==========================================================================
// Shared A2/A3 C32 buffer offsets, in bytes.
namespace KdaForward::Arch22::Chunk32 {
constexpr uint32_t KiB = 1024;
constexpr uint32_t Chunk = 32;
constexpr uint32_t KeyDim = 128;
constexpr uint32_t ValueDim = 128;
constexpr uint32_t GroupChunks = 4;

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

static_assert(P + 48 * KiB == MA && MA + 4 * KiB == Ccorr);
static_assert(KresP + PFieldBytes == MA && PHalfBytes == 4 * KiB);
static_assert(Ccorr + 8 * KiB == Score && Score + 8 * KiB == D);
static_assert(D + 16 * KiB == Delta && Delta + 64 * KiB == State);
static_assert(State + 32 * KiB == RecordBytes);
static_assert(StateL1 + 2 * 32 * KiB == L1Bytes);
static_assert(UbBytes == 180 * KiB && UbBytes <= 192 * KiB);
static_assert(DeltaL0C + 64 * KiB == L0CBytes);
static_assert((RecordBytes & 255U) == 0);
} // namespace KdaForward::Arch22::Chunk32


// ==========================================================================
// Core Plan
// ==========================================================================
// Shared by Host, device specializations and the independent CPU protocol test.
// Logical tasks/slots are independent of physical workers.
namespace KdaC32Core {
enum class Family : uint64_t { H4Dense=1,H8Dense=2,H4Cu=3,H8Cu=4 };
constexpr uint64_t Version=1;
// Base UB layout: UbBytes=180KiB; packed gamma adds8KiB;
// dense gate-preindex adds128B. Compare live allocation to available capacity,
// not a nominal192KiB (the actual A3 query reports196352B, not196608B).
constexpr uint64_t RequiredUb=180*1024+8*1024+128;
struct Capabilities {
    uint64_t arch,aic,aiv,ub,l1,l0a,l0b,l0c;
};
struct Plan {
    uint64_t version,family,activeAic,scoreAic,consumerAic,prepareAiv,
        consumerAiv,valueBands,slots,logicalTasks,layoutId;
};
struct Packet {
    uint64_t heads,chunks,dual,hasInitial,exportState,sequences;
    int64_t cu[4];
    Plan plan;
    FlashKdaC32Core::StateIO state;
    uint64_t lowerBits,roundsOffset,metadataVersion,tokenBegin,countsOffset;
};
static_assert(sizeof(Plan)==88 && sizeof(Packet)==240 &&
    offsetof(Packet,cu)==48 && offsetof(Packet,plan)==80 && offsetof(Packet,state)==168 && offsetof(Packet,lowerBits)==200 && offsetof(Packet,countsOffset)==232);

constexpr Plan Geometry(Family family,uint64_t active)
{
    const bool dense=family==Family::H4Dense || family==Family::H8Dense;
    const uint64_t heads=family==Family::H4Dense || family==Family::H4Cu ? 4:8;
    const uint64_t consumers=2*heads,producers=active-consumers;
    const uint64_t slots=family==Family::H4Dense ? 16U:(dense?8U:4U);
    return {Version,uint64_t(family),active,producers,consumers,
        family==Family::H4Cu ? 2*producers:2*active,
        family==Family::H4Cu ? 2*consumers:0,dense?2U:1U,slots,
        dense?heads:3*heads,uint64_t(family)};
}
constexpr bool SupportedFamily(Family family) {
    return uint64_t(family)>=1 && uint64_t(family)<=4;
}
constexpr bool Fits(const Capabilities& c,uint64_t active)
{
    // Live peak includes packed gamma and128B gate-preindex scratch.
    // Zero/unknown capacities fail closed; ACL's UB=0 is not a capacity proof.
    return c.arch==2201 && (active==20 || active==24) && active<=c.aic &&
        2*active<=c.aiv && c.ub>=RequiredUb && c.l1>=200*1024 &&
        c.l0a>=64*1024 && c.l0b>=56*1024 && c.l0c>=128*1024;
}
inline bool Select(const Capabilities& c,Family family,uint64_t requested,Plan& plan)
{
    // No measured 24-worker policy yet. Resource availability alone never
    // promotes an unmeasured H/T combination. 24 is an explicit dev control.
    const uint64_t active=requested==0 ? 20:requested;
    if(!SupportedFamily(family) || !Fits(c,active))return false;
    plan=Geometry(family,active);return true;
}
template<Family F,uint32_t Active> struct StaticPlan {
    static_assert(SupportedFamily(F) && (Active==20 || Active==24));
    static constexpr auto Value=Geometry(F,Active);
    static constexpr uint32_t Producers=Value.scoreAic,Consumers=Value.consumerAic,
        Supply=Value.prepareAiv,Slots=Value.slots,Bands=Value.valueBands,
        Tasks=Value.logicalTasks;
    static_assert(Producers+Consumers==Active &&
        Value.prepareAiv+Value.consumerAiv==2*Active);
};
} // namespace KdaC32Core


// ==========================================================================
// Owner Head
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::NativeOwnerHead {
__aicore__ inline uint32_t Head(uint32_t heads,uint32_t producers,uint32_t group,uint32_t lane){return (group+producers*lane)%heads;}
}


// ==========================================================================
// Slots8 Layout
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::NativeSlots8Layout {
constexpr uint32_t Slots=8,FlagsPerHeadBand=7232;
__aicore__ inline uint64_t Free(uint32_t aiv,uint32_t slot,uint32_t index){return 2ULL*Slots*aiv*32+(uint64_t(slot)*aiv+index)*128;}
__aicore__ inline uint64_t Factor(uint32_t aiv,uint32_t slot,uint32_t index){return 2ULL*Slots*aiv*32+uint64_t(Slots)*aiv*128+uint64_t(aiv)*32+(uint64_t(slot)*aiv+index)*128;}
__aicore__ inline uint64_t Solve(uint32_t aiv,uint32_t slot,uint32_t index){return 2ULL*Slots*aiv*32+2ULL*Slots*aiv*128+uint64_t(aiv)*32+(uint64_t(slot)*aiv+index)*128;}
__aicore__ inline uint64_t FlagBytes(uint32_t aiv){return uint64_t(aiv)*(448ULL*Slots+32);}
}

namespace KdaForward::Arch22::Chunk32::NativeSlots16Layout {
constexpr uint32_t Slots=16,FlagsPerHeadBand=14400;
__aicore__ inline uint64_t Free(uint32_t aiv,uint32_t slot,uint32_t index){return 2ULL*Slots*aiv*32+(uint64_t(slot)*aiv+index)*128;}
__aicore__ inline uint64_t Factor(uint32_t aiv,uint32_t slot,uint32_t index){return 2ULL*Slots*aiv*32+uint64_t(Slots)*aiv*128+uint64_t(aiv)*32+(uint64_t(slot)*aiv+index)*128;}
__aicore__ inline uint64_t Solve(uint32_t aiv,uint32_t slot,uint32_t index){return 2ULL*Slots*aiv*32+2ULL*Slots*aiv*128+uint64_t(aiv)*32+(uint64_t(slot)*aiv+index)*128;}
__aicore__ inline uint64_t FlagBytes(uint32_t aiv){return uint64_t(aiv)*(448ULL*Slots+32);}
}


// ==========================================================================
// H4 Tasks
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::NativeH4CubeSchedule {
constexpr uint32_t Heads=4,Supply=40;
struct Job {uint32_t head,chunk,task,local;};
__aicore__ inline Job Decode(uint32_t f){return Job{f%Heads,f/Heads,f%Heads,f/Heads};}
__aicore__ inline uint32_t Head(uint32_t consumer,uint32_t bands){return consumer/bands;}
__aicore__ inline uint32_t Band(uint32_t consumer,uint32_t bands){return consumer%bands;}
}


// ==========================================================================
// H8 Tasks
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::NativeH8CubeSchedule {
constexpr uint32_t Heads=8,Bands=2,Slots=8,Supply=40,Consumers=16,Producers=4;
constexpr uint32_t RecordBytes=180*1024,MetadataBytes=1024,FlagsPerHeadBand=7232;
constexpr uint64_t HeadBytes=Slots*(RecordBytes+MetadataBytes);
constexpr uint64_t ScratchBytes=Heads*Bands*RecordBytes;
constexpr uint64_t FlagsBytes=Heads*Bands*FlagsPerHeadBand;
constexpr uint64_t GammaFlagsBytes=Heads*Slots*128;
constexpr uint64_t WorkspaceBytes=Heads*HeadBytes+ScratchBytes+FlagsBytes+GammaFlagsBytes+34*1024;
struct Job {uint32_t head,chunk,task,local;};
__aicore__ inline Job Decode(uint32_t f){return Job{f%Heads,f/Heads,f%Heads,f/Heads};}
__aicore__ inline uint32_t Head(uint32_t consumer,uint32_t bands){return consumer/bands;}
__aicore__ inline uint32_t Band(uint32_t consumer,uint32_t bands){return consumer%bands;}
static_assert(Supply%Heads==0 && Supply/Heads<Slots);
static_assert(Consumers==Heads*Bands && Consumers+Producers==20);
static_assert(WorkspaceBytes==14969856);
}


// ==========================================================================
// Varlen Tasks
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::CuSchedule {
constexpr uint32_t Heads=4,Consumers=8,Producers=12,Tasks=12;
struct Job {uint32_t head,chunk,task,local;};
__aicore__ inline bool Supported(uint32_t firstCut,uint32_t shortChunks,uint32_t chunks){
    return firstCut>0 && firstCut<shortChunks && shortChunks<=chunks/2;
}
// Four long streams (seq2) and four short streams (seq0 followed by seq1).
// Feed both from step0. Once short streams end, compact the long tail;
// no invalid padded jobs or unmatched hardware flag tokens are introduced.
__aicore__ inline Job Decode(uint32_t f,uint32_t firstCut,uint32_t shortChunks){
    uint32_t head,chunk;
    if(f<8*shortChunks){
        const uint32_t stream=f%8,step=f/8;head=stream%4;
        chunk=stream<4?shortChunks+step:step;
    }else{
        const uint32_t tail=f-8*shortChunks;head=tail%4;chunk=2*shortChunks+tail/4;
    }
    const uint32_t seq=chunk>=shortChunks?2U:(chunk>=firstCut?1U:0U);
    return Job{head,chunk,seq*4+head,chunk-(seq==2?shortChunks:(seq==1?firstCut:0U))};
}
__aicore__ inline uint32_t Encode(uint32_t chunk,uint32_t head,uint32_t shortChunks){
    if(chunk<shortChunks)return chunk*8+4+head;
    const uint32_t step=chunk-shortChunks;
    return step<shortChunks?step*8+head:8*shortChunks+(step-shortChunks)*4+head;
}
}


// ==========================================================================
// Varlen Roles
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::CuSplitSchedule {
constexpr uint32_t Heads=8,Consumers=16,Producers=4,Tasks=24;
__aicore__ inline int32_t SupplyWorker(uint32_t group,uint32_t lane){
    if(group<4)return int32_t(2*group+lane);
    const uint32_t consumer=group-4;
    if(lane==0)return int32_t(8+consumer);
    return consumer>=8?int32_t(24+consumer-8):-1;
}
__aicore__ inline int32_t CorrHead(uint32_t group,uint32_t lane){return group>=4 && group<12 && lane==1?int32_t(group-4):-1;}
struct Job {uint32_t head,chunk,task,local;};
__aicore__ inline bool Supported(uint32_t a,uint32_t b,uint32_t n){return a>0 && a<b && b<=n/2;}
__aicore__ inline Job Decode(uint32_t f,uint32_t a,uint32_t b){
    uint32_t head,chunk;
    if(f<16*b){const uint32_t stream=f%16,step=f/16;head=stream%8;chunk=stream<8?b+step:step;}
    else{const uint32_t tail=f-16*b;head=tail%8;chunk=2*b+tail/8;}
    const uint32_t seq=chunk>=b?2U:(chunk>=a?1U:0U);
    return Job{head,chunk,seq*8+head,chunk-(seq==2?b:(seq==1?a:0U))};
}
__aicore__ inline uint32_t Encode(uint32_t chunk,uint32_t head,uint32_t b){
    if(chunk<b)return 16*chunk+8+head;
    const uint32_t step=chunk-b;return step<b?16*step+head:16*b+8*(step-b)+head;
}
}


// ==========================================================================
// Tail Layout
// ==========================================================================
namespace KdaC32Tail {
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
} // namespace KdaC32Tail


// ==========================================================================
// Core Sync
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::Repair {
__aicore__ inline uint32_t Group() {
#if defined(__DAV_C220_VEC__)
    return AscendC::GetBlockIdx()/2;
#else
    return AscendC::GetBlockIdx();
#endif
}
}


// ==========================================================================
// Bounded cross-core counters
// ==========================================================================
namespace KdaForward::Arch22::Chunk32 {
struct FusedTilingData {
    uint64_t nChunks,scaleBf16,gateScaleBits,headNum,seqLen;
    uint64_t hasInitialState,outputFinalState,qkGroup,taskCount,hvNumReal;
    uint64_t blockNum,varlenMode,outTokenMajor,epsilonBits,gateFlags;
    uint64_t cuData[1025];
};

// Cross-core flags have a bounded hardware counter. Rotate each direction
// after fifteen handshakes, as in the existing A5 SyncCV implementation.
__aicore__ inline uint32_t VecReadyFlag(uint32_t chunk,uint32_t stage) {
    return ((chunk*3+stage)/15)&1U;
}
__aicore__ inline uint32_t CubeReadyFlag(uint32_t chunk,uint32_t stage) {
    return 2U+(((chunk*3+stage)/15)&1U);
}
__aicore__ inline uint32_t StateReadyFlag(uint32_t chunk) {
    return 4U+((chunk/15)&1U);
}

}


// ==========================================================================
// Producer record layout and epochs
// ==========================================================================
#ifndef KDA_C32_INDEPENDENT_Y_INPUTS
#define KDA_C32_INDEPENDENT_Y_INPUTS false
#endif

namespace KdaForward::Arch22::Chunk32 {
constexpr uint32_t PcSlots=4;
template<bool BF> struct PcBridgeType {using Type=float;};
template<> struct PcBridgeType<true> {using Type=bfloat16_t;};
constexpr uint32_t PcMetadataBytes=KiB;
constexpr uint32_t PcHeadBytes=PcSlots*(RecordBytes+PcMetadataBytes);
// DAV2201 scalar bypass stores only affect the first 32 B of each 128 B
// segment. One consumer lane writes each epoch, and its producer lane only
// reads it; keep every epoch in a distinct aligned segment.
constexpr uint32_t PcFreeEpochStride=128;

__aicore__ inline __gm__ int32_t *PcFreeEpochPtr(
    GM_ADDR flagBase,uint32_t aivCount,uint32_t slot,uint32_t producerIndex)
{
    const uint64_t offset=2*PcSlots*aivCount*32ULL+
        (uint64_t(slot)*aivCount+producerIndex)*PcFreeEpochStride;
    return reinterpret_cast<__gm__ int32_t *>(flagBase+offset);
}

__aicore__ inline __gm__ int32_t *PcFactorEpochPtr(
    GM_ADDR flagBase,uint32_t aivCount,uint32_t slot,uint32_t producerIndex)
{
    const uint64_t factorBase=2*PcSlots*aivCount*32ULL+
        uint64_t(PcSlots)*aivCount*PcFreeEpochStride+aivCount*32ULL;
    return reinterpret_cast<__gm__ int32_t *>(flagBase+factorBase+
        (uint64_t(slot)*aivCount+producerIndex)*PcFreeEpochStride);
}

__aicore__ inline __gm__ int32_t *PcSolveEpochPtr(
    GM_ADDR flagBase,uint32_t aivCount,uint32_t slot,uint32_t producerIndex)
{
    const uint64_t solveBase=2*PcSlots*aivCount*32ULL+
        uint64_t(PcSlots)*aivCount*PcFreeEpochStride+aivCount*32ULL+
        uint64_t(PcSlots)*aivCount*PcFreeEpochStride;
    return reinterpret_cast<__gm__ int32_t *>(flagBase+solveBase+
        (uint64_t(slot)*aivCount+producerIndex)*PcFreeEpochStride);
}

__aicore__ inline void PcWaitEpoch(__gm__ int32_t *epoch,uint32_t expected)
{
    while(AscendC::ReadGmBypassDCache<int32_t>(epoch)<int32_t(expected)) {
        // The producer has useful lookahead work before reaching this wait.
        // On a miss, avoid an unbounded dense GM scalar-read stream.
        const uint64_t retry=AscendC::GetSystemCycle()+4;
        while(AscendC::GetSystemCycle()<retry) {}
    }
}
template<uint64_t InitDelay=16,uint64_t MaxDelay=64>
__aicore__ inline void PcWaitEpochBackoff(__gm__ int32_t *epoch,uint32_t expected)
{
    uint64_t delay=InitDelay;
    while(AscendC::ReadGmBypassDCache<int32_t>(epoch)<int32_t(expected)) {
        const uint64_t retry=AscendC::GetSystemCycle()+delay;
        while(AscendC::GetSystemCycle()<retry) {}
        if(delay<MaxDelay)delay=delay*2;
    }
}

}


// ==========================================================================
// Tail packing and token addressing
// ==========================================================================
namespace KdaForward::Arch22::Chunk32::NativeTail {
template<class L> struct Memory {
    __aicore__ static inline uint32_t Begin(GM_ADDR config,uint32_t seq) {
        return uint32_t(reinterpret_cast<const __gm__ uint64_t*>(config)[6+seq]);
    }
    __aicore__ static inline uint32_t End(GM_ADDR config,uint32_t seq) {
        return uint32_t(reinterpret_cast<const __gm__ uint64_t*>(config)[7+seq]);
    }
    __aicore__ static inline uint32_t Chunks(GM_ADDR config,uint32_t seq) {
        const uint32_t n=End(config,seq)-Begin(config,seq);return n/32+(n%32!=0);
    }
    __aicore__ static inline uint32_t Rows(GM_ADDR config,uint32_t seq) {return (End(config,seq)-Begin(config,seq))%32;}
    __aicore__ static inline bool Partial(GM_ADDR config,uint32_t seq,uint32_t local) {return Rows(config,seq)!=0 && local+1==Chunks(config,seq);}
    __aicore__ static inline uint32_t Token(GM_ADDR config,uint32_t seq,uint32_t local) {return Partial(config,seq,local)?0:Begin(config,seq)+32*local;}
    __aicore__ static inline uint32_t OutputToken(GM_ADDR config,uint32_t seq,uint32_t local) {return Partial(config,seq,local)?0:Begin(config,seq)+32*local;}
    __aicore__ static inline uint32_t VirtualCut(GM_ADDR config,uint32_t seq) {
        uint32_t n=0;for(uint32_t s=0;s<seq;++s)n+=Chunks(config,s);return n;
    }
    template<class T> __aicore__ static inline void Input(AscendC::GlobalTensor<T>& tensor,
        GM_ADDR workspace,GM_ADDR config,uint32_t seq,uint32_t local,uint64_t field) {
        if(Partial(config,seq,local)) tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace+L::Sequence(seq)+field));
    }
    template<class T> __aicore__ static inline void Output(AscendC::GlobalTensor<T>& tensor,
        GM_ADDR workspace,GM_ADDR config,uint32_t seq,uint32_t local) {
        if(Partial(config,seq,local)) tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace+L::Sequence(seq)+L::Output));
    }
#if defined(__DAV_C220_VEC__)
    template<class T> __aicore__ static inline void PackField(AscendC::LocalTensor<T> tile,
        GM_ADDR input,GM_ADDR output,uint32_t start,uint32_t head,uint32_t rows) {
        AscendC::Duplicate(tile,static_cast<T>(0),32*128);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::GlobalTensor<T> source,target;source.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input));target.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        constexpr uint16_t blocks=128*sizeof(T)/32;
        // Every q/k/v/g row is 256/512 bytes, even at an arbitrary seq start.
        AscendC::DataCopyParams in{uint16_t(rows),blocks,uint16_t((L::H-1)*blocks),0};
        AscendC::DataCopy(tile,source[(uint64_t(start)*L::H+head)*128],in);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::DataCopyParams out{32,blocks,0,uint16_t((L::H-1)*blocks)};
        AscendC::DataCopy(target[head*128],tile,out);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
    __aicore__ static inline void Pack(GM_ADDR q,GM_ADDR k,GM_ADDR v,GM_ADDR g,GM_ADDR beta,
        GM_ADDR workspace,GM_ADDR config,uint32_t worker) {
        if(worker>=L::H*L::S)return;
        const uint32_t seq=worker/L::H,head=worker%L::H,rows=Rows(config,seq);
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,16*1024);
        if(rows) {
            const uint32_t start=End(config,seq)-rows;const auto base=workspace+L::Sequence(seq);
            auto bf=ub.Get<bfloat16_t>();auto fp=ub.Get<float>();
            PackField(bf,q,base+L::Q,start,head,rows);PackField(bf,k,base+L::K,start,head,rows);
            PackField(bf,v,base+L::V,start,head,rows);PackField(fp,g,base+L::G,start,head,rows);
            if(head==0) {
                AscendC::Duplicate(fp,0.0F,32*L::H);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::GlobalTensor<float> source,target;source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta));target.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+L::Beta));
                AscendC::DataCopyExtParams cp{1,uint32_t(rows*L::H*sizeof(float)),0,0,0};
                AscendC::DataCopyPadExtParams<float> pad{true,0,uint8_t((8-(rows*L::H)%8)%8),0.0F};
                AscendC::DataCopyPad(fp,source[uint64_t(start)*L::H],cp,pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
                AscendC::DataCopy(target,fp,32*L::H);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            }
        }
        // No mutable GM control metadata: every core derives virtual cuts
        // from the immutable SDK tiling. Only raw tail data crosses this barrier.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    __aicore__ static inline void Finish(GM_ADDR workspace,GM_ADDR output,GM_ADDR config,uint32_t worker) {
        if(worker>=L::H*L::S)return;
        const uint32_t seq=worker/L::H,head=worker%L::H,rows=Rows(config,seq);if(!rows)return;
        AscendC::TPipe pipe;AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,8*1024);auto tile=ub.Get<bfloat16_t>();
        AscendC::GlobalTensor<bfloat16_t> source,target;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+L::Sequence(seq)+L::Output));target.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
        AscendC::DataCopyParams in{uint16_t(rows),8,uint16_t((L::H-1)*8),0};AscendC::DataCopy(tile,source[head*128],in);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::DataCopyParams out{uint16_t(rows),8,0,uint16_t((L::H-1)*8)};
        AscendC::DataCopy(target[(uint64_t(End(config,seq)-rows)*L::H+head)*128],tile,out);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif
};
} // namespace KdaForward::Arch22::Chunk32::NativeTail

#endif // per-configuration device declarations


#if FLASH_KDA_C32_ROUTE==17 || FLASH_KDA_C32_ROUTE==18
namespace KdaForward::Arch22::Chunk32::Persistent {
constexpr uint32_t RealHeads=FLASH_KDA_C32_ROUTE==17 ? 4:8;
constexpr uint32_t Stripes=8/RealHeads,Owners=8,Slots=8,Bands=2,Columns=64;
constexpr uint32_t MetadataBytes=1024,HeadBytes=Slots*(RecordBytes+MetadataBytes);
constexpr uint32_t RawQ=Delta,RawK=RawQ+8*KiB,RawV=RawK+8*KiB;
constexpr uint32_t RawG=RawV+8*KiB,RawBeta=RawG+16*KiB,RawEnd=RawBeta+128;
static_assert(RawEnd<=State && Slots==NativeSlots8Layout::Slots && Owners==NativeH8CubeSchedule::Heads);
struct Counts {uint32_t first,second;};
struct Job {uint32_t head,stripe,owner,local,sequence,realLocal,token,rows;};
struct Cursor {uint32_t sequence,prefix;};
__aicore__ inline Counts ReadCounts(GM_ADDR workspace,GM_ADDR config) {
    const auto* packet=reinterpret_cast<const __gm__ FlashKdaC32Core::Packet*>(config);
    GM_ADDR p=workspace+packet->countsOffset;
    return {uint32_t(AscendC::ReadGmBypassDCache<int32_t>(reinterpret_cast<__gm__ int32_t*>(p))),
        uint32_t(AscendC::ReadGmBypassDCache<int32_t>(reinterpret_cast<__gm__ int32_t*>(p+128)))};
}
__aicore__ inline Job Decode(uint32_t f,Counts counts) {
    const uint32_t ordinal=f/RealHeads,head=f%RealHeads;
    const uint32_t m=counts.first<counts.second ? counts.first:counts.second;
    const uint32_t stripe=ordinal<2*m ? ordinal%2:uint32_t(counts.second>counts.first);
    const uint32_t local=ordinal<2*m ? ordinal/2:ordinal-m;
    return {head,stripe,stripe*RealHeads+head,local,0,0,0,0};
}
__aicore__ inline __gm__ uint32_t* StripeBitsPtr(GM_ADDR workspace,GM_ADDR config) {
    const auto* packet=reinterpret_cast<const __gm__ FlashKdaC32Core::Packet*>(config);
    return reinterpret_cast<__gm__ uint32_t*>(workspace+packet->countsOffset+512);
}
__aicore__ inline void LoadStripeMask(GM_ADDR workspace,GM_ADDR config,uint32_t sequences,uint32_t (&mask)[4]) {
    mask[0]=mask[1]=mask[2]=mask[3]=0U;
    if constexpr(Stripes==2) {
        __gm__ uint32_t* bits=StripeBitsPtr(workspace,config);
        const uint32_t words=(sequences+31U)/32U;
        const uint32_t lim=words<4U ? words:4U;
        for(uint32_t w=0;w<lim;++w)mask[w]=AscendC::ReadGmBypassDCache<uint32_t>(bits+w);
    }
}
__aicore__ inline Job Locate(Job job,GM_ADDR cu,uint32_t sequences,Cursor& cursor) {
    const auto* boundaries=reinterpret_cast<const __gm__ int64_t*>(cu);
    for(;cursor.sequence<sequences;cursor.sequence+=Stripes) {
        const uint32_t begin=uint32_t(boundaries[cursor.sequence]),end=uint32_t(boundaries[cursor.sequence+1]);
        const uint32_t chunks=(end-begin)/32+((end-begin)%32!=0);
        if(job.local<cursor.prefix+chunks) {
            job.sequence=cursor.sequence;job.realLocal=job.local-cursor.prefix;
            job.token=begin+32*job.realLocal;const uint32_t remaining=end-job.token;
            job.rows=remaining<32 ? remaining:32;return job;
        }
        cursor.prefix+=chunks;
    }
    job.sequence=sequences;return job; // diagnostic detects impossible mapping
}
__aicore__ inline Job LocateStriped(Job job,GM_ADDR cu,uint32_t sequences,Cursor& cursor,
    __gm__ uint32_t* stripeBits,const uint32_t (&stripeMask)[4]) {
    const auto* boundaries=reinterpret_cast<const __gm__ int64_t*>(cu);
    for(;cursor.sequence<sequences;++cursor.sequence) {
        const uint32_t s=cursor.sequence;
        const uint32_t w=s<128U ? stripeMask[s>>5] : AscendC::ReadGmBypassDCache<uint32_t>(stripeBits+(s>>5));
        if(((w>>(s&31U))&1U)!=job.stripe)continue;
        const uint32_t begin=uint32_t(boundaries[cursor.sequence]),end=uint32_t(boundaries[cursor.sequence+1]);
        const uint32_t chunks=(end-begin)/32+((end-begin)%32!=0);
        if(job.local<cursor.prefix+chunks) {
            job.sequence=cursor.sequence;job.realLocal=job.local-cursor.prefix;
            job.token=begin+32*job.realLocal;const uint32_t remaining=end-job.token;
            job.rows=remaining<32 ? remaining:32;return job;
        }
        cursor.prefix+=chunks;
    }
    job.sequence=sequences;return job; // diagnostic detects impossible mapping
}
__aicore__ inline GM_ADDR Record(GM_ADDR workspace,const Job& job) {
    return workspace+uint64_t(job.owner)*HeadBytes+uint64_t(job.local%Slots)*RecordBytes;
}
#if defined(__DAV_C220_VEC__)
__aicore__ inline void CountSequences(GM_ADDR workspace,GM_ADDR config,GM_ADDR cu) {
    if(AscendC::GetBlockIdx()!=0)return;
    const auto* packet=reinterpret_cast<const __gm__ FlashKdaC32Core::Packet*>(config);
    const auto* boundaries=reinterpret_cast<const __gm__ int64_t*>(cu);
    const uint32_t sequences=uint32_t(packet->sequences);
    uint32_t counts[2]={0,0};
    if(cu!=nullptr && sequences>0) {
        if constexpr(Stripes==1) {
            for(uint32_t seq=0;seq<sequences;++seq) {
                const uint32_t n=uint32_t(boundaries[seq+1]-boundaries[seq]);
                counts[0]+=n/32+(n%32!=0);
            }
        } else {
            __gm__ uint32_t* bits=StripeBitsPtr(workspace,config);
            if(sequences<=128U) {
                uint32_t seqChunks[128];
                uint8_t used[128];
                uint32_t words[4]={0U,0U,0U,0U};
                for(uint32_t s=0;s<sequences;++s) {
                    const uint32_t n=uint32_t(boundaries[s+1]-boundaries[s]);
                    seqChunks[s]=n/32+(n%32!=0);used[s]=0;
                }
                // Greedy LPT: assign longest unassigned sequence to lighter stripe.
                for(uint32_t step=0;step<sequences;++step) {
                    uint32_t best=0,bestLen=0;
                    for(uint32_t s=0;s<sequences;++s) {
                        if(!used[s] && seqChunks[s]>bestLen){bestLen=seqChunks[s];best=s;}
                    }
                    used[best]=1;
                    const uint32_t stripe=counts[0]<=counts[1] ? 0U:1U;
                    counts[stripe]+=bestLen;
                    if(stripe==1U)words[best>>5]|=(1U<<(best&31U));
                }
                const uint32_t nwords=(sequences+31U)/32U;
                for(uint32_t w=0;w<nwords;++w)AscendC::WriteGmBypassDCache<uint32_t>(bits+w,words[w]);
            } else {
                uint32_t curWord=0U;
                for(uint32_t s=0;s<sequences;++s) {
                    const uint32_t n=uint32_t(boundaries[s+1]-boundaries[s]);
                    const uint32_t c=n/32+(n%32!=0);
                    const uint32_t stripe=counts[0]<=counts[1] ? 0U:1U;
                    counts[stripe]+=c;
                    if(stripe==1U)curWord|=(1U<<(s&31U));
                    if((s&31U)==31U || s+1==sequences){
                        AscendC::WriteGmBypassDCache<uint32_t>(bits+(s>>5),curWord);
                        curWord=0U;
                    }
                }
            }
        }
    }
    GM_ADDR p=workspace+packet->countsOffset;
    AscendC::WriteGmBypassDCache<int32_t>(reinterpret_cast<__gm__ int32_t*>(p),int32_t(counts[0]));
    AscendC::WriteGmBypassDCache<int32_t>(reinterpret_cast<__gm__ int32_t*>(p+128),int32_t(counts[1]));
    if constexpr(FlashKdaC32Core::PersistentDiagnosticTrace) {
        const uint64_t marker[4]={0x4b444146554c4c32ULL,reinterpret_cast<uint64_t>(workspace),RealHeads,packet->sequences};
        for(uint32_t j=0;j<4;++j)AscendC::WriteGmBypassDCache<uint64_t>(reinterpret_cast<__gm__ uint64_t*>(p+256)+j,marker[j]);
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}
#endif
} // namespace KdaForward::Arch22::Chunk32::Persistent
#endif
