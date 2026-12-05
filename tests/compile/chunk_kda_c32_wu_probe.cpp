// Actual-factor arithmetic/layout probe. Uploaded factors/state are diagnostic only.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_wu.h"
extern "C" __global__ __aicore__ void chunk_kda_c32_wu_probe(
    GM_ADDR factors,GM_ADDR values,GM_ADDR states,GM_ADDR products,GM_ADDR diagnostic,
    GM_ADDR unused0,GM_ADDR unused1,GM_ADDR unused2,GM_ADDR workspace,
    GM_ADDR unused3,GM_ADDR unused4,GM_ADDR config,GM_ADDR unused5,uint64_t sync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(sync);
    using namespace KdaForward::Arch22::Chunk32;
    const auto* cfg=reinterpret_cast<const __gm__ uint64_t*>(config);
    const uint32_t heads=uint32_t(cfg[0]),jobs=uint32_t(cfg[1]);
#if defined(__DAV_C220_VEC__)
    const uint32_t group=AscendC::GetBlockIdx()/2,lane=AscendC::GetSubBlockIdx();
#else
    const uint32_t group=AscendC::GetBlockIdx();
#endif
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> f,rec,prod,diag,st,v;
    st.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(states));
    v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(values));
    rec.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(workspace+group*RecordBytes));
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,L1Bytes);pipe.InitBuffer(l0a,8*KiB);
    pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,L0CBytes);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();
    auto cc=l0c.Get<float>();
#elif defined(__DAV_C220_VEC__)
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,64*KiB);
    auto beta=ub.GetWithOffset<float>(16,0);
    auto rk=ub.GetWithOffset<bfloat16_t>(2048,KiB),rv=ub.GetWithOffset<bfloat16_t>(2048,5*KiB);
    auto work=ub.GetWithOffset<float>(2048,9*KiB),rows=ub.GetWithOffset<float>(128,17*KiB);
    auto wk=ub.GetWithOffset<bfloat16_t>(2048,18*KiB),bv=ub.GetWithOffset<bfloat16_t>(2048,22*KiB);
    auto uu=ub.GetWithOffset<float>(2048,26*KiB),dd=ub.GetWithOffset<float>(2048,34*KiB);
    auto yy=ub.GetWithOffset<bfloat16_t>(2048,42*KiB);
#endif
    uint32_t ordinal=0;
    for(uint32_t job=group;job<jobs;job+=20,++ordinal) {
        const uint32_t head=job%heads,chunk=job/heads;
        f.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(factors+uint64_t(job)*29*KiB));
        prod.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(products+uint64_t(job)*WuProductBytes));
        diag.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(diagnostic+uint64_t(job)*WuProbeBytes));
#if defined(__DAV_C220_VEC__)
        AscendC::GlobalTensor<float> meta;meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(factors+uint64_t(job)*29*KiB+28*KiB));
        AscendC::DataCopy(beta,meta[lane*16],16);
        AscendC::DataCopy(rk,f[8*KiB/2+lane*2048],2048);
        AscendC::DataCopyParams inputRows{16,8,static_cast<uint16_t>((heads-1)*8),0};
        AscendC::DataCopy(rv,v[((uint64_t(chunk)*32+lane*16)*heads+head)*128],inputRows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        WuBeta16(rk,beta,work,rows,wk);WuBeta16(rv,beta,work,rows,bv);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(rec[D/2+lane*2048],wk,2048);
        AscendC::DataCopy(rec[Ccorr/2+lane*2048],bv,2048);
        AscendC::DataCopy(diag[40*KiB/2+lane*2048],bv,2048);
        AscendC::DataCopy(diag[48*KiB/2+lane*2048],wk,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(WuVecFlag(ordinal,0));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(WuCubeFlag(ordinal));
        AscendC::GlobalTensor<float> u,d;
        u.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(products+uint64_t(job)*WuProductBytes+8*KiB));
        d.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(diagnostic+uint64_t(job)*WuProbeBytes+16*KiB));
        AscendC::DataCopy(uu,u[lane*2048],2048);AscendC::DataCopy(dd,d[lane*2048],2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Sub(uu,uu,dd,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(yy,uu,AscendC::RoundMode::CAST_RINT,2048);AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(diag[32*KiB/2+lane*2048],yy,2048);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(WuVecFlag(ordinal,1));
#elif defined(__DAV_C220_CUBE__)
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(WuVecFlag(ordinal,0));
        AscendC::Nd2NzParams small{};small.ndNum=1;small.nValue=32;small.dValue=32;
        small.srcDValue=32;small.dstNzNStride=1;small.dstNzC0Stride=32;
        AscendC::DataCopy(nz[ML1/2],f[24*KiB/2],small);
        LoadProjectFactor32(nz[KplusL1/2],rec[D/2]);
        LoadProjectFactor32(nz[CcorrL1/2],rec[Ccorr/2]);
        AscendC::GlobalTensor<float> w,u,d;
        w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(diagnostic+uint64_t(job)*WuProbeBytes));
        u.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(products+uint64_t(job)*WuProductBytes+8*KiB));
        d.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(diagnostic+uint64_t(job)*WuProbeBytes+16*KiB));
        WuProduct32(nz[ML1/2],nz[KplusL1/2],aa,bb,cc,w,prod,true);
        WuProduct32(nz[ML1/2],nz[CcorrL1/2],aa,bb,cc,u,prod,false);
        LoadProjectFactor32(nz[KplusL1/2],prod);
        LoadProjectState128(nz[StateL1/2],st[uint64_t(head)*128*128]);
        ProjectState32<false,128,true>(nz[KplusL1/2],nz[StateL1/2],aa,bb,cc,d);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(WuCubeFlag(ordinal));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(WuVecFlag(ordinal,1));
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
