#include <cassert>
#include <cstdint>
#include <iostream>
#include <set>
#define __aicore__
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_native_slots8_layout.h"
int main(){
    using namespace KdaForward::Arch22::Chunk32::NativeSlots8Layout;
    uint32_t fields=0;
    for(uint32_t h:{4U,8U})for(uint32_t b:{1U,2U}){
        const uint32_t aiv=2*h*b;std::set<uint64_t> used;
        for(uint32_t slot=0;slot<Slots;++slot)for(uint32_t index=0;index<aiv;++index){
            for(auto at:{Free(aiv,slot,index),Factor(aiv,slot,index),Solve(aiv,slot,index)}){
                assert(at%128==0 && at+128<=FlagBytes(aiv));assert(used.insert(at).second);++fields;
            }
        }
        assert(used.size()==3*Slots*aiv);assert(*used.rbegin()+128==FlagBytes(aiv));assert(FlagBytes(aiv)==uint64_t(h)*b*FlagsPerHeadBand);
    }
    const uint64_t h4b2=4ULL*8*181*1024+8ULL*180*1024+8ULL*FlagsPerHeadBand+4ULL*8*128+32*1024;
    assert(h4b2==7500288);
    std::cout<<"PASS CPU-only actual eight-slot address contract, fields="<<fields<<", h4_b2_bytes="<<h4b2<<"; no NPU precision/speed claim\n";
}
