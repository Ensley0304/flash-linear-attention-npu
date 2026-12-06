#!/usr/bin/env python3
"""Generate separate CorePlan OpTypes; frozen S1 OpTypes stay available as controls."""
import argparse,json,re
from pathlib import Path
import generate_native_adapters as native
ROOT=native.ROOT
FUSED=ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused'

def specs():
    return json.loads(Path(__file__).with_name('native_adapter_specs.json').read_text(encoding='utf-8'))['configs']

def files():
    rows=specs();names={r['op_name']:r['op_name'].replace('KdaC32','KdaC32Core',1) for r in rows}
    directories={r['directory']:r['directory'].replace('kda_c32_','kda_c32_core_',1) for r in rows}
    for path,value in native.files():
        if path.suffix=='.md':continue
        parts=path.relative_to(ROOT).as_posix()
        for old,new in directories.items():
            parts=parts.replace(old,new);value=value.replace(old,new)
        for old,new in names.items():value=value.replace(old,new)
        if path.name.endswith('_def.cpp'):
            value=value.replace('KdaC32Native::Define(*this);',
                'KdaC32Native::Define(*this);this->Attr("requested_aic").AttrType(OPTIONAL).Int(0);')
        if path.name.endswith('_tiling.h'):
            value=value.replace('chunk_kda_c32_tiling_data.h','chunk_kda_c32_core_data.h').replace('KdaC32NativeTilingData','KdaC32CoreTilingData')
        if path.name.endswith('_tiling.cpp'):
            value=value.replace('chunk_kda_c32_tiling_processor.h','chunk_kda_c32_core_processor.h')
            value=value.replace('const auto status=TilingKdaC32Native(',
                'uint64_t active=0;const auto status=TilingKdaC32Core(')
            value=re.sub(r'(Variant::\w+)\);',r'\1,active);',value)
            value=re.sub(r'GET_TPL_TILING_KEY\(uint64_t\((\d+)\)\)',r'GET_TPL_TILING_KEY(uint64_t(\1),active)',value)
            value=re.sub(r'if\(status==ge::GRAPH_SUCCESS\) context->SetTilingKey\((GET_TPL_TILING_KEY\(uint64_t\((\d+)\),active\))\);',
                lambda m:'''if(status==ge::GRAPH_SUCCESS) {
        const uint64_t key='''+m[1]+''';context->SetTilingKey(key);
        const char* audit=std::getenv("KDA_C32_CORE_AUDIT");
        if(audit!=nullptr && std::strcmp(audit,"1")==0)
            std::fprintf(stderr,"KDA_CORE_SDK variant='''+m[2]+''' active=%llu key=%llu block=%llu mix=%llu\\n",
                (unsigned long long)active,(unsigned long long)key,
                (unsigned long long)active,(unsigned long long)(2*active));
    }''',value)
        if path.name.endswith('_tiling_key.h'):
            value=re.sub(r'(ASCENDC_TPL_UINT_DECL\(NATIVE_VARIANT,8,ASCENDC_TPL_UI_LIST,\d+\))\);',
                r'\1,\n    ASCENDC_TPL_UINT_DECL(ACTIVE_AIC,8,ASCENDC_TPL_UI_LIST,20,24));',value)
            value=re.sub(r'(ASCENDC_TPL_UINT_SEL\(NATIVE_VARIANT,ASCENDC_TPL_UI_LIST,\d+\))\)\);',
                r'\1,\n    ASCENDC_TPL_UINT_SEL(ACTIVE_AIC,ASCENDC_TPL_UI_LIST,20,24)));',value)
        if path.parent.name=='op_kernel' and path.suffix=='.cpp':
            value=value.replace('_native_', '_core_').replace('::Native','::Core')
            value=value.replace('template<uint32_t NATIVE_VARIANT>','template<uint32_t NATIVE_VARIANT,uint32_t ACTIVE_AIC>')
            value=value.replace('::Run(', '::Run<ACTIVE_AIC>(')
            value=value.replace('KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);',
                'KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);\n    static_assert(ACTIVE_AIC==20 || ACTIVE_AIC==24);')
        if path.name.endswith('_tiling_key.h'):
            value=value.replace('Generated fixed variant identity; one reachable template per internal op.',
                'Generated SDK identities: separate OpType, fixed family, active20/24 specializations.')
        yield ROOT/parts,value
    prefix=(FUSED/'op_host/native/chunk_kda_c32_tiling_data.h').read_text(encoding='utf-8')
    prefix=prefix.replace('KdaC32NativeTilingData','KdaC32CoreTilingData')
    fields='\n'.join('TILING_DATA_FIELD_DEF(uint64_t,'+n+');' for n in
        ('version','family','activeAic','scoreAic','consumerAic','prepareAiv','consumerAiv','valueBands','slots','logicalTasks','layoutId'))
    prefix=prefix.replace('END_TILING_DATA_DEF;',fields+'\nEND_TILING_DATA_DEF;')
    # CompileInfo is defined by the original shared validator include.
    prefix=prefix.replace('struct KdaC32NativeCompileInfo {};','')
    yield FUSED/'op_host/native/chunk_kda_c32_core_data.h',prefix

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args()
    count=0
    for path,value in files():
        raw=value.encode()
        if a.check:assert path.read_bytes()==raw,path
        else:path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
        count+=1
    print('core adapters',count,'checked' if a.check else 'generated')
if __name__=='__main__':main()
