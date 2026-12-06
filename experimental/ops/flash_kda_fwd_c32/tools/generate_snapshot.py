#!/usr/bin/env python3
"""Namespace-only snapshots of the exact accepted S2 complete math bodies."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]
OP=ROOT/'experimental/ops/flash_kda_fwd_c32'
BASE='9011ac0b093ffdddf5137c522ce8e274e5dd4892'
ARCH=ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22'
INCLUDE=re.compile(r'(#\s*include\s*")([^"\n]+)(")')
CACHE={}
def canonical(path):
    path=path.resolve();key=path.relative_to(ROOT).as_posix()
    if key not in CACHE:
        raw=subprocess.check_output(['git','show',BASE+':'+key],cwd=ROOT)
        assert raw==path.read_bytes(),('working production source differs',key)
        CACHE[key]=raw
    return CACHE[key]
def closure(path,found=None):
    found=set() if found is None else found;path=path.resolve()
    if path in found:return found
    found.add(path)
    for m in INCLUDE.finditer(canonical(path).decode()):
        target=(path.parent/m[2]).resolve()
        if target.is_file():
            target.relative_to(ROOT);closure(target,found)
        else:assert not m[2].startswith('.'),('unresolved local include',path,m[2])
    return found
def replace_tokens(s,mapping):
    return re.sub(r'\b(?:'+ '|'.join(re.escape(k) for k in sorted(mapping,key=len,reverse=True))+r')\b',lambda m:mapping[m[0]],s) if mapping else s
def generate():
    rows=json.loads(canonical(ROOT/'scripts/kda_c32_autonomous/native_adapter_specs.json'))['configs']
    assert len(rows)==14
    outputs={};variants=[]
    for number,row in enumerate(rows,1):
        root=ARCH/row['header'].replace('_native_','_core_')
        paths=sorted(closure(root),key=lambda p:p.relative_to(ROOT).as_posix())
        short={p:f'h{i:03d}.h' for i,p in enumerate(paths)};prefix=f'FLC32V{number:02d}_'
        namespace=set();macros=set()
        for path in paths:
            s=canonical(path).decode()
            for n in re.findall(r'\bnamespace\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)\s*\{',s):namespace.update(n.split('::'))
            macros.update(re.findall(r'^\s*#\s*define\s+([A-Za-z_]\w*)',s,re.M))
            macros.update(re.findall(r'\bKDA_[A-Za-z0-9_]+\b',s))
        assert not namespace.intersection({'AscendC','std'}),('unexpected shared namespace in local math',namespace)
        mapping={n:prefix+n for n in sorted(namespace|macros)}
        # Every original per-config compile flag is isolated together with its uses.
        for definition in row['defines']:
            key=definition.split('=',1)[0];mapping[key]=prefix+key
        inverse={v:k for k,v in mapping.items()};records=[]
        for path in paths:
            original=canonical(path).decode();includes=list(INCLUDE.finditer(original))
            transformed=INCLUDE.sub(lambda m:m[1]+short.get((path.parent/m[2]).resolve(),m[2])+m[3],original)
            transformed=replace_tokens(transformed,mapping)
            normalized=replace_tokens(transformed,inverse);index=0
            def restore_include(m):
                nonlocal index
                original_name=includes[index][2];index+=1
                return m[1]+original_name+m[3]
            normalized=INCLUDE.sub(restore_include,normalized)
            assert normalized==original,('reversible namespace/include transform failed',path)
            destination=OP/'op_kernel/impl'/f'v{number:02d}'/short[path]
            outputs[destination]=transformed.encode()
            records.append(dict(source=path.relative_to(ROOT).as_posix(),source_sha256=hashlib.sha256(original.encode()).hexdigest(),
                destination=destination.relative_to(OP).as_posix(),destination_sha256=hashlib.sha256(transformed.encode()).hexdigest(),reverse_byte_equal=True))
        origin=ROOT/'fla/ops/ascendc/kda'/row['directory'].replace('kda_c32_','kda_c32_core_',1)/'op_kernel'/(row['directory'].replace('kda_c32_','kda_c32_core_',1)+'.cpp')
        entry=canonical(origin).decode();actual_defines=re.findall(r'^#define (KDA_\w+) (.+)$',entry,re.M)
        assert [n+'='+v for n,v in actual_defines]==row['defines'],('compile flags differ from measured entry',row['id'])
        ns=row['namespace'].replace('Native','Core',1)
        variants.append(dict(number=number,id=row['id'],native_variant=row['variant'],entry_source=origin.relative_to(ROOT).as_posix(),
            entry_source_sha256=hashlib.sha256(entry.encode()).hexdigest(),defines=row['defines'],
            private_defines=[mapping[d.split('=',1)[0]]+'='+d.split('=',1)[1] for d in row['defines']],
            include=f'impl/v{number:02d}/'+short[root.resolve()],
            run_namespace='::'.join(mapping[n] for n in ('KdaForward','Arch22','Chunk32',ns)),
            token_map=mapping,files=records))
    preamble=['// Generated namespace-only mathematical snapshots. See source-provenance.json.','#pragma once']
    for row in variants:
        preamble+=['#define '+d.replace('=',' ',1) for d in row['private_defines']]
        preamble+=['#include "'+row['include']+'"']
    outputs[OP/'op_kernel/variant_bodies.h']=('\n'.join(preamble)+'\n').encode()
    shared=[]
    source_root=ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused'
    copies=[(source_root/'op_kernel/arch22/chunk_kda_fwd_32_core_plan.h','core_plan.h',{'KdaC32Core':'FlashKdaC32Core'}),
        (source_root/'op_kernel/arch22/chunk_kda_fwd_32_tail_layout.h','tail_layout.h',{'KdaC32Tail':'FlashKdaC32Tail'}),
        (source_root/'op_host/native/chunk_kda_c32_plan.h','plan.h',{'KdaC32Native':'FlashKdaC32Plan','KdaC32Tail':'FlashKdaC32Tail','chunk_kda_c32_tail_layout.h':'tail_layout.h'})]
    for source,name,mapping in copies:
        raw=canonical(source);transformed=raw.decode()
        for old,new in mapping.items():transformed=transformed.replace(old,new)
        inverse=transformed
        for old,new in sorted(mapping.items(),key=lambda pair:len(pair[1]),reverse=True):inverse=inverse.replace(new,old)
        assert inverse.encode()==raw
        destination=OP/'op_kernel/shared'/name;outputs[destination]=transformed.encode()
        shared.append(dict(source=source.relative_to(ROOT).as_posix(),source_sha256=hashlib.sha256(raw).hexdigest(),
            destination=destination.relative_to(OP).as_posix(),sha256=hashlib.sha256(transformed.encode()).hexdigest(),reverse_byte_equal=True))
    outputs[OP/'docs/shared-plan-provenance.json']=(json.dumps(shared,indent=2)+'\n').encode()
    report=dict(production_commit=BASE,scope='14 unchanged mathematical configurations; namespace/macro/include names only',
        all_reverse_normalized_sources_byte_equal=True,precomputed_factors=False,formal_runtime_dependency=False,
        variants=variants,shared_headers=shared,unique_original_files=len(CACHE),generated_headers=sum(p.suffix=='.h' for p in outputs))
    outputs[OP/'source-provenance.json']=(json.dumps(report,indent=2)+'\n').encode()
    return outputs,report
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args()
    outputs,report=generate()
    for path,raw in outputs.items():
        if a.check:assert path.read_bytes()==raw,path
        else:path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    print(json.dumps(dict(variants=len(report['variants']),headers=report['generated_headers'],original_sources=report['unique_original_files'],reverse_byte_equal=True)))
if __name__=='__main__':main()
