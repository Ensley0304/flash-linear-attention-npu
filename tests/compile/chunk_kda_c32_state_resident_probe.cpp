// Component only: uploaded F/H/Kres/Ubf/P. No FULL or performance claim.
#include "kernel_operator.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_state_map.h"
extern "C" __global__ __aicore__ void chunk_kda_c32_state_resident_probe(
    GM_ADDR input,GM_ADDR output,GM_ADDR unused0,GM_ADDR unused1,GM_ADDR unused2,
    GM_ADDR unused3,GM_ADDR unused4,GM_ADDR unused5,GM_ADDR unused6,
    GM_ADDR unused7,GM_ADDR unused8,GM_ADDR config,GM_ADDR unused9,uint64_t sync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSyncBaseAddr(sync);
#if defined(__DAV_C220_CUBE__)
    using namespace KdaForward::Arch22::Chunk32;
    const uint32_t jobs=uint32_t(*reinterpret_cast<const __gm__ uint64_t*>(config));
    constexpr uint32_t InputBytes=88*KiB,StepBytes=112*KiB,OutputBytes=2*StepBytes;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1;AscendC::TBuf<AscendC::TPosition::A2> l0a;
    AscendC::TBuf<AscendC::TPosition::B2> l0b;AscendC::TBuf<AscendC::TPosition::CO1> l0c;
    pipe.InitBuffer(l1,120*KiB);pipe.InitBuffer(l0a,32*KiB);pipe.InitBuffer(l0b,32*KiB);pipe.InitBuffer(l0c,64*KiB);
    auto nz=l1.Get<bfloat16_t>(),aa=l0a.Get<bfloat16_t>(),bb=l0b.Get<bfloat16_t>();auto cc=l0c.Get<float>();
    MapEvents e;e.Init(pipe);auto localReady=pipe.AllocEventID<AscendC::HardEvent::FIX_MTE1>();
    for(uint32_t job=AscendC::GetBlockIdx();job<jobs;job+=20) {
        AscendC::GlobalTensor<bfloat16_t> in;in.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input+uint64_t(job)*InputBytes));
        LoadProjectState128(nz,in);LoadProjectState128(nz[32*KiB/2],in[32*KiB/2]);
        LoadProjectFactor32(nz[64*KiB/2],in[64*KiB/2]);LoadProjectFactor32(nz[72*KiB/2],in[72*KiB/2]);
        LoadProjectFactor32(nz[80*KiB/2],in[80*KiB/2]);
        for(uint32_t step=0;step<2;++step) {
            const uint32_t oldOffset=(step==0?32:88)*KiB/2,newOffset=(step==0?88:32)*KiB/2;
            GM_ADDR base=output+uint64_t(job)*OutputBytes+step*StepBytes;
            AscendC::GlobalTensor<float> hp,projection;AscendC::GlobalTensor<bfloat16_t> hn;
            hp.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base));hn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(base+64*KiB));
            projection.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(base+96*KiB));
            MapDot128<128,false,true,false>(nz,nz[oldOffset],aa,bb,cc,hp,e);
            MapDot128<32,true,false,true>(nz[64*KiB/2],nz[72*KiB/2],aa,bb,cc,hp,e);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
            auto global=AscendC::FixpipeParamsV220(128,128,128,128,false);global.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,DeltaNdOutput>(hn,cc,global);
            // C1 must be NZ, dstStride is in 32B units: 128 rows * 16 BF16 / 16 = 128.
            auto local=AscendC::FixpipeParamsV220(128,128,128,128,false);local.quantPre=QuantMode_t::F322BF16;
            AscendC::Fixpipe<bfloat16_t,float,AscendC::CFG_NZ>(nz[newOffset],cc,local);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localReady));AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE1>(static_cast<event_t>(localReady));
            // The projection reads the on-chip state directly; no GM reload.
            BulkLeft<32,128>(aa,nz[80*KiB/2]);BulkRight<128,128>(bb,nz[newOffset]);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<event_t>(e.load));
            AscendC::MmadParams mm{};mm.m=32;mm.n=128;mm.k=128;mm.cmatrixInitVal=true;AscendC::Mmad(cc,aa,bb,mm);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<event_t>(e.input));
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<event_t>(e.result));
            auto fp=AscendC::FixpipeParamsV220(128,32,32,128,false);fp.quantPre=QuantMode_t::NoQuant;
            AscendC::Fixpipe<float,float,ProjectNdOutput>(projection,cc,fp);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<event_t>(e.free));
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<event_t>(e.l1));
    }
    AscendC::PipeBarrier<PIPE_ALL>();e.Release(pipe);pipe.ReleaseEventID<AscendC::HardEvent::FIX_MTE1>(localReady);
#endif
}
