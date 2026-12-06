#!/usr/bin/env python3
"""Generate explicit tail siblings while preserving every aligned source byte.

Only physical token addressing, tail staging and final valid-row copy differ.
The generated C++ is checked in and reviewed like ordinary kernel source.
"""
from pathlib import Path
import argparse
ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22'

def function(text,name):
    import re
    match=re.search(r'__aicore__ inline [^\n]*\b'+name+r'\(',text);assert match,name
    start=match.start();opening=text.index('{',match.end());depth=1;end=opening+1
    while depth:
        if text[end]=='{':depth+=1
        elif text[end]=='}':depth-=1
        end+=1
    return start,end,text[start:end]

def change_function(text,name,fn):
    begin,end,old=function(text,name);new=fn(old);assert new!=old,name
    return text[:begin]+new+text[end:]

def once(text,old,new):
    assert text.count(old)==1,(old,text.count(old));return text.replace(old,new)

def input_selection(heads):
    return f'''\n    const uint32_t seq=task/{heads},token=TailMemory::Token(config,seq,local);
    TailMemory::Input(qg,workspace,config,seq,local,TailLayout::Q);TailMemory::Input(kg,workspace,config,seq,local,TailLayout::K);
    TailMemory::Input(vg,workspace,config,seq,local,TailLayout::V);TailMemory::Input(gg,workspace,config,seq,local,TailLayout::G);
    TailMemory::Input(bg,workspace,config,seq,local,TailLayout::Beta);
'''

def parallel_tail():
    text=(DIR/'chunk_kda_fwd_32_native_cu_parallel.h').read_text()
    text=text.replace('::NativeCuParallel {','::NativeCuParallelTail {')
    text=once(text,'#pragma once','#pragma once\n#include "chunk_kda_fwd_32_tail_memory.h"\n#include "chunk_kda_fwd_32_tail_prepare.h"')
    mark='namespace KdaForward::Arch22::Chunk32::NativeCuParallelTail {'
    text=once(text,mark,mark+'\nusing TailLayout=KdaC32Tail::Layout<4,3,10453760>;\nusing TailMemory=NativeTail::Memory<TailLayout>;')
    def prepare(s):
        s=once(s,'uint32_t ordinal,uint32_t firstCut,uint32_t shortChunks)','uint32_t ordinal,uint32_t firstCut,uint32_t shortChunks,GM_ADDR config)')
        mark='    uint64_t before=0,waited=0;'
        s=once(s,mark,'''    const uint32_t seq=task/Heads,token=TailMemory::Token(config,seq,local);
    TailMemory::Input(q,workspace,config,seq,local,TailLayout::Q);TailMemory::Input(k,workspace,config,seq,local,TailLayout::K);
    TailMemory::Input(v,workspace,config,seq,local,TailLayout::V);TailMemory::Input(g,workspace,config,seq,local,TailLayout::G);
    TailMemory::Input(beta,workspace,config,seq,local,TailLayout::Beta);
'''+mark)
        s=s.replace('PcPrepareOwnedFactors(','NativeTail::PcPrepareOwnedFactorsUnaligned(')
        return s.replace('chunk*32,head,Heads','token,head,Heads').replace('uint64_t(chunk)*32*Heads','uint64_t(token)*Heads')
    text=change_function(text,'Prepare',prepare)
    def produce(s):
        import re
        s=once(s,'uint32_t chunks,uint32_t firstCut,uint32_t shortChunks)','uint32_t chunks,uint32_t firstCut,uint32_t shortChunks,GM_ADDR config)')
        return re.sub(r'Prepare<Heads,Producers>\(([^;]+)\);',lambda m:'Prepare<Heads,Producers>('+m[1]+',config);',s)
    text=change_function(text,'Produce',produce)
    def consume(s):
        s=once(s,'    const auto* boundaries=reinterpret_cast<const __gm__ uint64_t*>(cu);','    // Virtual boundaries are derived from immutable SDK tiling, not mutable workspace.')
        s=once(s,'firstCut=uint32_t(boundaries[1]/32),shortChunks=uint32_t(boundaries[2]/32)','firstCut=TailMemory::VirtualCut(config,1),shortChunks=TailMemory::VirtualCut(config,2)')
        s=once(s,'endChunk=uint32_t(boundaries[sequence+1]/32)','endChunk=TailMemory::VirtualCut(config,sequence+1)')
        mark='        GM_ADDR rec=workspace+'
        s=once(s,mark,'''        const uint32_t inputToken=TailMemory::Token(config,sequence,local),outputToken=TailMemory::OutputToken(config,sequence,local);
#if defined(__DAV_C220_CUBE__)
        auto currentOut=out;TailMemory::Output(currentOut,workspace,config,sequence,local);
#elif defined(__DAV_C220_VEC__)
        auto currentV=vg;TailMemory::Input(currentV,workspace,config,sequence,local,TailLayout::V);
#endif
'''+mark)
        s=s.replace('vg[(uint64_t(chunk*32+lane*16)*heads+head)','currentV[(uint64_t(inputToken+lane*16)*heads+head)')
        s=s.replace('vg[(uint64_t(chunk*32+lane*16+row)*heads+head)','currentV[(uint64_t(inputToken+lane*16+row)*heads+head)')
        return once(s,'out[(uint64_t(chunk)*32*heads+head)*128+band*Columns]','currentOut[(uint64_t(outputToken)*heads+head)*128+band*Columns]')
    text=change_function(text,'Consume',consume)
    def run(s):
        s=once(s,'const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const auto* bounds=reinterpret_cast<const __gm__ uint64_t*>(cu);','const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);')
        s=once(s,'firstCut=uint32_t(bounds[1]/32),shortChunks=uint32_t(bounds[2]/32)','firstCut=TailMemory::VirtualCut(config,1),shortChunks=TailMemory::VirtualCut(config,2)')
        s=once(s,'if(bounds[0]!=0 || bounds[3]!=uint64_t(chunks)*32 || bounds[1]%32 || bounds[2]%32 || !CuSchedule::Supported(firstCut,shortChunks,chunks))return;','if(!CuSchedule::Supported(firstCut,shortChunks,chunks))return;')
        s=once(s,'Initialize(workspace,4);AscendC::SyncAll<false>();','''Initialize(workspace,4);
#if defined(__DAV_C220_VEC__)
    TailMemory::Pack(q,k,v,g,beta,workspace,config,2*Repair::Group()+AscendC::GetSubBlockIdx());
#endif
    AscendC::SyncAll<false>();''')
        s=once(s,'workspace,chunks,firstCut,shortChunks);','workspace,chunks,firstCut,shortChunks,config);')
        s=once(s,'Consume(v,initial,workspace,output,final,config,cu);','Consume(v,initial,workspace,output,final,config,workspace+TailLayout::Meta);')
        return s[:-1]+'''    AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
    TailMemory::Finish(workspace,output,config,2*Repair::Group()+AscendC::GetSubBlockIdx());
#endif
}'''
    text=change_function(text,'Run',run)
    return text

def generate():
    gate=function((DIR/'chunk_kda_fwd_32_prepare.h').read_text(),'PrepareGatePrefix32')[2]
    gate=gate.replace('PrepareGatePrefix32(','PrepareGatePrefix32Unaligned(')
    gate=once(gate,'AscendC::DataCopy(betaRaw, betaInput[uint64_t(token) * heads],Chunk * heads);',
        'AscendC::DataCopyExtParams betaCopy{1,uint32_t(Chunk*heads*sizeof(float)),0,0,0};\n    AscendC::DataCopyPadExtParams<float> betaPad{false,0,0,0.0F};\n    AscendC::DataCopyPad(betaRaw,betaInput[uint64_t(token)*heads],betaCopy,betaPad);')
    gate=once(gate,'aLog.SetValue(0, aLogInput.GetValue(head));',
        'AscendC::DataCopyExtParams logCopy{1,sizeof(float),0,0,0};\n    AscendC::DataCopyPadExtParams<float> logPad{true,0,7,0.0F};\n    AscendC::DataCopyPad(aLog,aLogInput[head],logCopy,logPad);')
    owned=function((DIR/'chunk_kda_fwd_32_pc.h').read_text(),'PcPrepareOwnedFactors')[2]
    owned=owned.replace('PcPrepareOwnedFactors(','PcPrepareOwnedFactorsUnaligned(').replace('PrepareGatePrefix32(','PrepareGatePrefix32Unaligned(')
    yield DIR/'chunk_kda_fwd_32_tail_prepare.h','// Generated tail-only input-copy sibling; original arithmetic/signals retained.\n#pragma once\n#include "chunk_kda_fwd_32_pc.h"\nnamespace KdaForward::Arch22::Chunk32::NativeTail {\n#if defined(__DAV_C220_VEC__)\n'+gate+'\n'+owned+'\n#endif\n}\n'
    for stem,ns,heads,seqs,base in (
        ('native_h4_cube_corr','NativeH4CubeCorr',4,1,7502336),
        ('native_h8_cube_corr','NativeH8CubeCorr',8,1,14969856),
        ('native_cu_cube_corr','NativeCuCubeCorr',8,3,20880896),
    ):
        text=(DIR/f'chunk_kda_fwd_32_{stem}.h').read_text();newns=ns+'Tail'
        text=text.replace(ns+'::',newns+'::').replace('::'+ns+' {','::'+newns+' {')
        text=once(text,'#pragma once','#pragma once\n#include "chunk_kda_fwd_32_tail_memory.h"\n#include "chunk_kda_fwd_32_tail_prepare.h"')
        mark='namespace KdaForward::Arch22::Chunk32::'+newns+' {'
        text=once(text,mark,mark+f'\nusing TailLayout=KdaC32Tail::Layout<{heads},{seqs},{base}>;\nusing TailMemory=NativeTail::Memory<TailLayout>;')
        def factors(s):
            s=once(s,'uint32_t chunk,uint32_t bank','uint32_t token,uint32_t bank')
            return s.replace('chunk*32','token').replace('PrepareGatePrefix32(','NativeTail::PrepareGatePrefix32Unaligned(')
        text=change_function(text,'PrepareFactorsGlobal',factors)
        text=change_function(text,'ScaleCubeCorr',lambda s:once(s,'uint32_t chunk,uint32_t head','uint32_t token,uint32_t head').replace('chunk*32','token'))
        def prepare(s):
            s=once(s,'uint32_t f,uint32_t bank)','uint32_t f,uint32_t bank,GM_ADDR config)')
            mark='    AscendC::GlobalTensor<bfloat16_t> record;'
            s=once(s,mark,input_selection(heads)+mark)
            return s.replace('head,chunk,bank,task,local);','head,token,bank,task,local);').replace('record,chunk,head,bank);','record,token,head,bank);')
        text=change_function(text,'PrepareOne',prepare)
        def produce(s):
            import re
            s=once(s,'uint32_t worker)','uint32_t worker,GM_ADDR config)')
            return re.sub(r'PrepareOne\(([^;]+)\);',lambda m:'PrepareOne('+m[1]+',config);',s)
        text=change_function(text,'ProduceVector',produce)
        def consume(s):
            if seqs==3:
                s=once(s,'    const auto* boundaries=reinterpret_cast<const __gm__ uint64_t*>(cu);','    // Virtual boundaries come directly from immutable SDK tiling.')
                s=once(s,'firstCut=uint32_t(boundaries[1]/32),shortChunks=uint32_t(boundaries[2]/32)','firstCut=TailMemory::VirtualCut(config,1),shortChunks=TailMemory::VirtualCut(config,2)')
                s=once(s,'endChunk=uint32_t(boundaries[sequence+1]/32)','endChunk=TailMemory::VirtualCut(config,sequence+1)')
            mark='        GM_ADDR rec=workspace+'
            injected=f'''        const uint32_t outputToken=TailMemory::OutputToken(config,{('0' if seqs==1 else 'sequence')},local);
        auto currentOut=out;TailMemory::Output(currentOut,workspace,config,{('0' if seqs==1 else 'sequence')},local);
'''
            s=once(s,mark,injected+mark)
            s=once(s,'out[(uint64_t(chunk)*32*heads+head)*128+band*Columns]','currentOut[(uint64_t(outputToken)*heads+head)*128+band*Columns]')
            return s
        text=change_function(text,'ConsumeCube',consume)
        def run(s):
            if seqs==3:
                s=once(s,'const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);const auto* bounds=reinterpret_cast<const __gm__ uint64_t*>(cu);','const auto* cfg=reinterpret_cast<const __gm__ Config*>(config);')
                s=once(s,'firstCut=uint32_t(bounds[1]/32),shortChunks=uint32_t(bounds[2]/32)','firstCut=TailMemory::VirtualCut(config,1),shortChunks=TailMemory::VirtualCut(config,2)')
                s=once(s,'if(bounds[0]!=0 || bounds[3]!=uint64_t(chunks)*32 || bounds[1]%32 || bounds[2]%32 || !CuSplitSchedule::Supported(firstCut,shortChunks,chunks))return;','if(!CuSplitSchedule::Supported(firstCut,shortChunks,chunks))return;')
            if seqs==1: # dense initializes and barriers on the same line
                s=once(s,'Initialize(workspace,Heads);AscendC::SyncAll<false>();','Initialize(workspace,Heads);\n    AscendC::SyncAll<false>();')
            pack='''#if defined(__DAV_C220_VEC__)
    TailMemory::Pack(q,k,v,g,beta,workspace,config,2*Repair::Group()+AscendC::GetSubBlockIdx());
#endif
'''
            first=s.index('    AscendC::SyncAll<false>();');s=s[:first]+pack+s[first:]
            s=once(s,'ConsumeCube(v,initial,workspace,output,final,config,cu);','ConsumeCube(v,initial,workspace,output,final,config,workspace+TailLayout::Meta);')
            if seqs==1:s=once(s,'2*group+AscendC::GetSubBlockIdx());','2*group+AscendC::GetSubBlockIdx(),config);')
            else:s=once(s,'shortChunks,worker);','shortChunks,worker,config);')
            finish='''    AscendC::SyncAll<false>();
#if defined(__DAV_C220_VEC__)
    TailMemory::Finish(workspace,output,config,2*Repair::Group()+AscendC::GetSubBlockIdx());
#endif
'''
            s=once(s,'    if(cfg->exportState){',finish+'    if(cfg->exportState){')
            return s
        text=change_function(text,'Run',run)
        yield DIR/f'chunk_kda_fwd_32_{stem}_tail.h','// Generated tail sibling; original aligned header is immutable.\n'+text
    yield DIR/'chunk_kda_fwd_32_native_cu_parallel_tail.h','// Generated tail sibling; original aligned header is immutable.\n'+parallel_tail()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args()
    for path,text in generate():
        data=text.encode()
        if a.check:assert path.read_bytes()==data,path
        else:path.write_bytes(data)
        print(path.relative_to(ROOT).as_posix())

if __name__=='__main__':main()
