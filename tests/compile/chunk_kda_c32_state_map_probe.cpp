// Component only: uploaded factors/W/U/state, never a FULL benchmark.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_state_map.h"
extern "C" __global__ __aicore__ void chunk_kda_c32_state_map_probe(
    GM_ADDR factors,GM_ADDR operands,GM_ADDR states,GM_ADDR products,GM_ADDR diagnostic,
    GM_ADDR unused0,GM_ADDR unused1,GM_ADDR unused2,GM_ADDR workspace,
    GM_ADDR unused3,GM_ADDR unused4,GM_ADDR config,GM_ADDR unused5,uint64_t sync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(sync);
    using namespace KdaForward::Arch22::Chunk32;
    const auto* cfg=reinterpret_cast<const __gm__ uint64_t*>(config);
    const uint32_t heads=uint32_t(cfg[0]),jobs=uint32_t(cfg[1]);const bool dual=cfg[2]!=0;
#if defined(__DAV_C220_VEC__)
    const uint32_t group=AscendC::GetBlockIdx()/2,lane=AscendC::GetSubBlockIdx();
#else
    const uint32_t group=AscendC::GetBlockIdx();
#endif
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<bfloat16_t> f,in,st,prod,diag;
    st.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(states));
#if defined(__DAV_C220_CUBE__)
    AscendC::TBuf<AscendC::TPosition::A1> l1;
    AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,120*KiB);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,64*KiB);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents events;events.Init(pipe);
#elif defined(__DAV_C220_VEC__)
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;pipe.InitBuffer(ub,132*KiB);
    auto ff=ub.GetWithOffset<float>(8192,0),zeroOrB=ub.GetWithOffset<float>(8192,32*KiB);
    auto residual=ub.GetWithOffset<float>(8192,64*KiB),gamma=ub.GetWithOffset<float>(64,128*KiB);
    auto hi=ub.GetWithOffset<bfloat16_t>(8192,96*KiB),lo=ub.GetWithOffset<bfloat16_t>(8192,112*KiB);
#endif
    uint32_t ordinal=0;
    for(uint32_t job=group;job<jobs;job+=20,++ordinal) {
        const uint32_t head=job%heads;
        f.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(factors+uint64_t(job)*29*KiB));
        in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(operands+uint64_t(job)*MapOperandsBytes));
        prod.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(products+uint64_t(job)*MapProductsBytes));
        diag.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(diagnostic+uint64_t(job)*MapDiagnosticBytes));
        AscendC::GlobalTensor<float> ftemp,fraw,bias,hproduct;
        ftemp.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(diagnostic+uint64_t(job)*MapDiagnosticBytes));
        fraw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(diagnostic+uint64_t(job)*MapDiagnosticBytes+64*KiB));
        bias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(products+uint64_t(job)*MapProductsBytes+64*KiB));
        hproduct.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(diagnostic+uint64_t(job)*MapDiagnosticBytes+128*KiB));
#if defined(__DAV_C220_CUBE__)
        LoadProjectFactor32(nz,f[16*KiB/2]);
        LoadProjectFactor32(nz[8*KiB/2],in);LoadProjectFactor32(nz[16*KiB/2],in[8*KiB/2]);
        MapDot128<32,true>(nz,nz[8*KiB/2],aa,bb,cc,ftemp,events);
        MapDot128<32,true>(nz,nz[16*KiB/2],aa,bb,cc,bias,events);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(MapCubeFlag(ordinal,0));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapVecFlag(ordinal,0));
        LoadProjectState128(nz[24*KiB/2],st[uint64_t(head)*128*128]);
        LoadProjectState128(nz[56*KiB/2],prod);
        if(dual) {
            LoadProjectState128(nz[88*KiB/2],prod[32*KiB/2]);
            MapDot128<128,false,true,false>(nz[56*KiB/2],nz[24*KiB/2],aa,bb,cc,hproduct,events);
            MapDot128<128,false,false,true>(nz[88*KiB/2],nz[24*KiB/2],aa,bb,cc,hproduct,events);
        } else MapDot128<128,false>(nz[56*KiB/2],nz[24*KiB/2],aa,bb,cc,hproduct,events);
        AscendC::CrossCoreSetFlag<0x2,PIPE_FIX>(MapCubeFlag(ordinal,1));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapVecFlag(ordinal,1));
#elif defined(__DAV_C220_VEC__)
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapCubeFlag(ordinal,0));
        AscendC::GlobalTensor<float> meta;meta.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(factors+uint64_t(job)*29*KiB+28*KiB));
        AscendC::DataCopy(ff,ftemp[lane*8192],8192);AscendC::DataCopy(gamma,meta[32+lane*64],64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Duplicate(zeroOrB,0.0f,8192);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(ff,zeroOrB,ff,8192);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        // Correctness-first diagonal generation. Its scalar cost is excluded
        // from any FULL claim and must be optimized in the online producer.
        for(uint32_t row=0;row<64;++row) {
            const uint32_t index=row*128+lane*64+row;
            ff.SetValue(index,ff.GetValue(index)+gamma.GetValue(row));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::Cast(hi,ff,AscendC::RoundMode::CAST_RINT,8192);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(residual,hi,AscendC::RoundMode::CAST_NONE,8192);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(residual,ff,residual,8192);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(lo,residual,AscendC::RoundMode::CAST_RINT,8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(fraw[lane*8192],ff,8192);
        AscendC::DataCopy(prod[lane*8192],hi,8192);AscendC::DataCopy(prod[32*KiB/2+lane*8192],lo,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(MapVecFlag(ordinal,0));
        AscendC::CrossCoreWaitFlag<0x2,PIPE_MTE2>(MapCubeFlag(ordinal,1));
        AscendC::DataCopy(ff,hproduct[lane*8192],8192);AscendC::DataCopy(zeroOrB,bias[lane*8192],8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Add(ff,ff,zeroOrB,8192);AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(hi,ff,AscendC::RoundMode::CAST_RINT,8192);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopy(diag[192*KiB/2+lane*8192],hi,8192);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::CrossCoreSetFlag<0x2,PIPE_MTE3>(MapVecFlag(ordinal,1));
#endif
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__DAV_C220_CUBE__)
    events.Release(pipe);
#endif
}
