#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_host/native/chunk_kda_c32_plan.h"
#include <cassert>
#include <iostream>
int main() {
    using namespace KdaC32Native;
    uint32_t checked=0;
    for(uint64_t tokens : {16384,131072}) for(uint64_t heads : {4,8}) {
        int64_t dense[]={0,static_cast<int64_t>(tokens)};
        int64_t cuts[]={0,static_cast<int64_t>(tokens/8),static_cast<int64_t>(3*tokens/8),static_cast<int64_t>(tokens)};
        for(size_t size : {0,2,4}) {
            const auto* cu=size==4 ? cuts : size==2 ? dense : nullptr;
            const Variant selected=Select(tokens,heads,cu,size);assert(selected!=Variant::None);
            for(uint32_t id=0;id<=7;++id) {
                Config config{};const auto variant=static_cast<Variant>(id);
                assert(MakeConfig(variant,tokens,heads,cu,size,config)==(variant==selected));++checked;
                if(variant==selected) {
                    assert(config.heads==heads && config.chunks==tokens/32 && !config.dual && !config.hasInitial && !config.exportState);
                    assert(config.sequences==(size==4 ? 3U : 1U));assert(WorkspaceBytes(variant)>0);
                    for(size_t i=0;i<(size==4 ? 4U : 2U);++i) assert(config.cu[i]==(size==4 ? cuts[i] : dense[i]));
                }
            }
        }
        for(size_t changed=0;changed<4;++changed) {
            ++cuts[changed];assert(Select(tokens,heads,cuts,4)==Variant::None);--cuts[changed];++checked;
        }
        assert(Select(tokens,heads,nullptr,4)==Variant::None);++checked;
    }
    for(uint64_t tokens : {0,32,672,16383,16385,131071,131073}) {
        assert(Select(tokens,4,nullptr,0)==Variant::None);++checked;
    }
    for(uint64_t heads : {0,1,2,3,5,7,9,16}) {
        assert(Select(16384,heads,nullptr,0)==Variant::None);++checked;
    }
    std::cout<<"PASS shared native plan "<<checked<<" valid/invalid route/config checks\n";
}
