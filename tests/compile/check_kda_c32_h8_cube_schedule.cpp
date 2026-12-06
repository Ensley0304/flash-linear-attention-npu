// CPU-only coverage, actual flag-address geometry, and randomized credit liveness.
#define __aicore__
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_native_h8_cube_schedule.h"
#include "../../fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_native_slots8_layout.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <vector>
namespace S=KdaForward::Arch22::Chunk32::NativeH8CubeSchedule;
namespace L=KdaForward::Arch22::Chunk32::NativeSlots8Layout;
int main(){
    constexpr unsigned Aiv=2*S::Consumers;
    static_assert(S::Slots==L::Slots && S::FlagsPerHeadBand==L::FlagsPerHeadBand);
    assert(L::FlagBytes(Aiv)==S::FlagsBytes);
    std::set<uint64_t> addresses;
    for(unsigned slot=0;slot<S::Slots;++slot){
        for(unsigned index=0;index<Aiv;++index){
            auto p=L::Free(Aiv,slot,index);assert(p%128==0 && p+4<=S::FlagsBytes);assert(addresses.insert(p).second);
        }
        for(unsigned index=0;index<2*S::Heads;++index){
            for(auto p:{L::Factor(Aiv,slot,index),L::Solve(Aiv,slot,index)}){
                assert(p%128==0 && p+4<=S::FlagsBytes);assert(addresses.insert(p).second);
            }
        }
    }
    unsigned trials=0;
    for(unsigned chunks:{1,2,8,9,21,512,4096}){
        const unsigned jobs=S::Heads*chunks;
        std::vector<unsigned> ownership(jobs,0);
        for(unsigned worker=0;worker<S::Supply;++worker)for(unsigned f=worker;f<jobs;f+=S::Supply){
            auto j=S::Decode(f);assert(j.head==worker%S::Heads && j.task==j.head && j.local==j.chunk);
            assert(j.chunk<chunks && j.head<S::Heads);++ownership[j.chunk*S::Heads+j.head];
        }
        assert(std::all_of(ownership.begin(),ownership.end(),[](unsigned v){return v==1;}));
        for(unsigned seed=0;seed<12;++seed){
            std::mt19937 rng(seed+chunks*37);
            std::array<unsigned,S::Supply> next{},phase{};
            std::array<unsigned,S::Producers> score{};
            std::array<unsigned,S::Consumers> state{};
            std::array<std::array<unsigned,S::Slots>,S::Heads> slotOwner{};
            std::vector<bool> prepared(jobs),scored(jobs),solved(jobs);
            std::vector<unsigned> released(jobs,0);
            std::iota(next.begin(),next.end(),0);std::iota(score.begin(),score.end(),0);
            std::vector<unsigned> actors(S::Supply+S::Producers+S::Consumers);std::iota(actors.begin(),actors.end(),0);
            unsigned completed=0,passes=0;
            while(completed<jobs*S::Bands){
                bool progress=false;std::shuffle(actors.begin(),actors.end(),rng);
                for(auto actor:actors){
                    if(actor<S::Supply){
                        unsigned &f=next[actor];if(f>=jobs)continue;auto j=S::Decode(f);
                        if(phase[actor]==0){
                            if(j.local>=S::Slots && released[f-S::Slots*S::Heads]!=S::Bands)continue;
                            // Real Prepare publishes FactorOdd, then FactorEven after BV/Gamma.
                            // Atomic publication here is conservative for score liveness.
                            assert(slotOwner[j.head][j.local%S::Slots]==(j.local<S::Slots?0:f-S::Slots*S::Heads+1));
                            slotOwner[j.head][j.local%S::Slots]=f+1;assert(!prepared[f]);prepared[f]=true;phase[actor]=1;progress=true;
                        }else if(scored[f]){assert(prepared[f] && !solved[f]);solved[f]=true;phase[actor]=0;f+=S::Supply;progress=true;}
                    }else if(actor<S::Supply+S::Producers){
                        unsigned &f=score[actor-S::Supply];if(f<jobs && prepared[f]){assert(!scored[f]);scored[f]=true;f+=S::Producers;progress=true;}
                    }else{
                        unsigned c=actor-S::Supply-S::Producers;unsigned &chunk=state[c];if(chunk>=chunks)continue;
                        unsigned head=S::Head(c,S::Bands),band=S::Band(c,S::Bands),f=chunk*S::Heads+head;
                        assert(head<S::Heads && band<S::Bands);
                        if(prepared[f] && solved[f]){
                            assert(slotOwner[head][chunk%S::Slots]==f+1 && released[f]<S::Bands);
                            ++released[f];++chunk;++completed;progress=true;
                        }
                    }
                }
                assert(progress && ++passes<jobs*8+100);
            }
            assert(std::all_of(released.begin(),released.end(),[](unsigned n){return n==S::Bands;}));++trials;
        }
    }
    std::cout<<"{\"passed\":true,\"randomized_liveness_trials\":"<<trials
        <<",\"workspace_bytes\":"<<S::WorkspaceBytes<<",\"distinct_epoch_addresses\":"<<addresses.size()
        <<",\"raw_v_src_stride_32B\":"<<(S::Heads-1)*8<<",\"band_source_columns\":128,\"score_aic\":4,\"state_aic\":16,\"s0_aiv\":40}\n";
}
