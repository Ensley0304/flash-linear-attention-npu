#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_projection.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_y.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_delta.h"
#ifndef BULK
#define BULK false
#endif
#ifndef ENTRY
#define ENTRY bulk_layout
#endif
#ifndef PROBE_N
#define PROBE_N 128
#endif
#ifndef PROBE_OP
#define PROBE_OP 0
#endif
using namespace KdaForward::Arch22::Chunk32;
template <uint32_t N>
__aicore__ inline void Probe(GM_ADDR a,GM_ADDR b,GM_ADDR identity,GM_ADDR out,uint32_t op) {
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,8*KiB);
    pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>();auto aa=l0a.Get<bfloat16_t>();
    auto bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    AscendC::GlobalTensor<bfloat16_t> ga,gb,gi;
    AscendC::GlobalTensor<float> go;
    ga.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(a));
    gb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(b));
    gi.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(identity));
    go.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out));
    if(op==0) {
        LoadProjectFactor32<128>(nz,ga);LoadProjectState128<N>(nz[8192],gb);
        ProjectState32<false,N,BULK>(nz,nz[8192],aa,bb,cc[8192],go);
    } else if(op==1) {
        LoadProjectFactor32<32>(nz,ga);LoadProjectFactor32<N>(nz[8192],gb);
        LoadProjectFactor32<128>(nz[16384],gi);
        ComputeY32<N,true,BULK>(nz,nz[8192],nz[32768],aa,bb,cc[8192]);
        // An unchanged identity Delta exposes every BF16 Y value as FP32 GM.
        ComputeDelta32<N,false>(nz[16384],nz[32768],aa,bb,cc[16384],go);
    } else {
        LoadProjectFactor32<128>(nz,ga);LoadProjectFactor32<N>(nz[8192],gb);
        ComputeDelta32<N,BULK>(nz,nz[8192],aa,bb,cc[16384],go);
    }
}
extern "C" __global__ __aicore__ void ENTRY(
    GM_ADDR a,GM_ADDR b,GM_ADDR identity,GM_ADDR out,GM_ADDR,GM_ADDR,GM_ADDR,
    GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR,GM_ADDR tiling,GM_ADDR) {
#if defined(PROBE_METADATA)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(PROBE_SYNC_BASE)
    AscendC::SetSyncBaseAddr(reinterpret_cast<uint64_t>(a));
#endif
#if defined(PROBE_METADATA_SPILL)
    volatile uint64_t spill[256];
    for(uint32_t i=0;i<256;++i) spill[i]=AscendC::GetBlockIdx()+i;
#endif
#if defined(PROBE_METADATA_SYNC)
    AscendC::SyncAll<false>();
#endif
#if defined(PROBE_METADATA_SPILL)
    uint64_t checksum=0;
    for(uint32_t i=0;i<256;++i) checksum+=spill[i];
#endif
    auto dst=reinterpret_cast<__gm__ int32_t *>(out);
#if defined(__DAV_C220_VEC__)
    dst+=8192;
#endif
    dst+=AscendC::GetBlockIdx()*32;
    AscendC::WriteGmBypassDCache<int32_t>(dst+0,int32_t(AscendC::GetBlockIdx()+1));
    AscendC::WriteGmBypassDCache<int32_t>(dst+1,int32_t(AscendC::GetSubBlockIdx()));
    AscendC::WriteGmBypassDCache<int32_t>(dst+2,int32_t(AscendC::GetBlockNum()));
#if defined(PROBE_METADATA_SPILL)
    AscendC::WriteGmBypassDCache<int32_t>(dst+3,int32_t(checksum));
#endif
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#if defined(__DAV_C220_CUBE__)
    Probe<PROBE_N>(a,b,identity,out,PROBE_OP);
#endif
#endif
}
