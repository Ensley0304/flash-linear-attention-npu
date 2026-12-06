#include <cassert>
#include <cstdint>
#include <iostream>
#define __aicore__
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_native_owner_head.h"
int main(){
    uint64_t checked=0;
    for(uint32_t heads:{4U,8U})for(uint32_t bands:{1U,2U}){
        const uint32_t producers=20-heads*bands;assert((2*producers)%heads==0);
        for(uint32_t group=0;group<producers;++group)for(uint32_t lane=0;lane<2;++lane){
            const uint32_t head=KdaForward::Arch22::Chunk32::NativeOwnerHead::Head(heads,producers,group,lane);
            for(uint32_t n=lane;n<1024;n+=2){assert((group+producers*n)%heads==head);++checked;}
            for(uint32_t row=0;row<32;++row)assert((row*heads+head)*4<(32*heads)*4);
        }
    }
    assert(188*1024+128<192*1024);
    std::cout<<"PASS CPU-only shared owner-head proof, jobs="<<checked<<"; no NPU precision/speed claim\n";
}
