// Reuse the established fourteen-argument hardware-sync bridge.
#include "../c32_replay_acl.cpp"
#include "../../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_host/native/chunk_kda_c32_plan.h"
#include "../../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_core_plan.h"
#include <cstring>
extern "C" int role_make_config(const int64_t* cu,uint64_t count,
    const KdaC32Core::Capabilities* actual,KdaC32Core::Packet* packet,uint64_t* workspace,uint32_t* blocks)
{
    if(!cu || count!=4 || !actual || !packet || !workspace || !blocks)return -1;
    if(cu[0]!=0 || cu[1]!=16384 || cu[2]!=49152 || cu[3]!=131072)return -2;
    int64_t cube=0,vector=0;
    if(replay_cube_count(0,&cube) || replay_vector_count(0,&vector))return -3;
    if(cube!=int64_t(actual->aic) || vector!=int64_t(actual->aiv))return -4;
    KdaC32Native::Config config{};KdaC32Core::Plan plan{};
    const auto variant=KdaC32Native::Variant::H8CuLong;
    if(!KdaC32Native::MakeConfig(variant,131072,8,cu,count,config) ||
        !KdaC32Core::Select(*actual,KdaC32Core::Family::H8Cu,20,plan))return -5;
    std::memcpy(packet,&config,sizeof(config));packet->plan=plan;
    *workspace=KdaC32Native::WorkspaceBytes(variant);*blocks=plan.activeAic;
    return 0;
}
