#!/usr/bin/env python3
"""Freeze existing S3 evidence using stdlib only; never opens an NPU context."""
import argparse,hashlib,json,subprocess,sys,tarfile,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scripts/kda_c32_autonomous'))
from index_tensor_storages import inspect,digest_file

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--version',default='v8');p.add_argument('--commit',required=True);a=p.parse_args()
    r=a.root;v=a.version;main=r/('main-17-'+v)
    summary=json.loads((main/'analysis/summary.json').read_text())
    assert summary['all_raw_tasks_accounted'] and len(summary['cases'])==17
    wheel=json.loads((r/('wheel-'+v+'-verification.json')).read_text())
    assert wheel['source_commit']==a.commit
    source=r/'build-source';head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()
    assert head==a.commit
    names=subprocess.check_output(['git','ls-files','-z','experimental','common','cmake','torch_custom/fla_npu/csrc','CMakeLists.txt'],cwd=source).decode().split(chr(0))
    sources=[]
    for name in filter(None,names):
        f=source/name
        if not f.is_file():continue
        blob=subprocess.check_output(['git','show',head+':'+name],cwd=source)
        actual=digest_file(f);expected=hashlib.sha256(blob).hexdigest()
        diagnostic='/docs/' in name or '/tools/' in name or name.endswith('README.md')
        assert actual==expected or diagnostic,name
        sources.append(dict(path=name,bytes=f.stat().st_size,sha256=actual,git_sha256=expected,git_equal=actual==expected,diagnostic_only=diagnostic))
    # Bind every physically mapped package library to the exact installed wheel.
    package_maps={};actuals=[];unique={}
    wheels={}
    for kind,path in [('fla_npu_experimental',wheel['wheel']),('fla_npu',wheel['formal_wheel'])]:
        with zipfile.ZipFile(path) as z:
            wheels[kind]={n.split('.data/purelib/',1)[-1]:(hashlib.sha256(z.read(n)).hexdigest(),n)
                for n in z.namelist() if n.endswith('.so')}
    for c in summary['cases']:
        case=main/'cases'/c['case'];d=json.loads((case/'result.json').read_text())
        assert d['precision_pass'] and d['output_nonfinite']==0 and d['S2_experimental_uint8_equal']
        actual=inspect(case/'actual-and-reused-original-golden.pt')
        assert actual['file_sha256']==d['actual_golden_file_sha256']
        bykey={t['key']:t for t in actual['tensors']}
        for key,digest in d['tensor_storage_sha256'].items():assert bykey[key]['logical_sha256']==digest
        ref=d['golden_reference'];paths=(d['raw_input_bank'],ref['container'])
        for path in paths:
            if path not in unique:unique[path]=inspect(path)
        bank=unique[paths[0]];golden=unique[paths[1]]
        assert bank['file_sha256']==d['raw_input_bank_sha256'] and golden['file_sha256']==ref['file_sha256']
        bkeys={t['key']:t for t in bank['tensors']};gkeys={t['key']:t for t in golden['tensors']}
        for i,name in enumerate(('q','k','v','g','beta','alog','dt')):assert bkeys['raw_inputs.'+str(i)]['logical_sha256']==d['input_sha256'][name]
        assert gkeys[ref['key']]['logical_sha256']==ref['tensor_storage_sha256']
        actuals.append(dict(case=c['case'],actual=actual,input_bank=paths[0],original_FP64_reference=ref,lossless_dedup=d['lossless_dedup']))
        for path,digest in d['mapped_libraries'].items():
            for kind,entries in wheels.items():
                marker='/site-packages/'+kind+'/'
                if marker not in path:continue
                package_root=Path(path.split(marker,1)[0]+'/site-packages/'+kind)
                resolved=Path(path).resolve()
                rel=kind+'/'+str(resolved.relative_to(package_root))
                expected,member=entries[rel]
                assert digest_file(path)==digest==expected,path
                package_maps[path]=dict(sha256=digest,resolved_path=str(resolved),wheel_member=member,package=kind)
        print('S3_INDEXED',c['case'],flush=True)
    out=dict(cases=actuals,reused_containers=unique,count=len(actuals),all_actual_logical_storage_sha_verified=True,
        original_FP64_reference_bytes_verified=True,no_torch_import=True,restricted_pickle_globals=True,NPU_context=False)
    (r/('actual-storage-index-'+v+'.json')).write_text(json.dumps(out,indent=2))
    objects=[]
    for f in (source/'build').rglob('*.o'):
        if digest_file(f) in set(wheel['packed_ELF_objects'].values()):objects.append(dict(path=str(f),sha256=digest_file(f),bytes=f.stat().st_size))
    assert objects
    build=r/('build-'+v+'-inputs.tar.gz')
    if not build.exists():
        with tarfile.open(build,'w:gz') as t:
            for name in ('build','build_out'):t.add(source/name,arcname=name)
    report=dict(source_commit=head,source_files=sources,all_compiled_tracked_sources_git_equal=True,packed_ELF_build_matches=objects,
        mapped_package_libraries=package_maps,wheel=wheel,build_archive=dict(path=str(build),bytes=build.stat().st_size,sha256=digest_file(build)),
        raw_csv=summary['raw_csv'],raw_tasks=summary['raw_tasks'],C64_ordered_triples=summary['C64_ordered_triples'],
        real24_device_test=False,A2_device_test=False,FINAL20_started=False,NPU_context=False)
    (r/('source-build-package-'+v+'-binding.json')).write_text(json.dumps(report,indent=2))
    files=[]
    for name in ('main-17-'+v,'offset-device-'+v):
        files.extend(f for f in (r/name).rglob('*') if f.is_file() and f.suffix in ('.json','.csv','.log','.txt','.py'))
    files.extend(f for f in r.iterdir() if f.is_file() and f.suffix in ('.json','.log','.trace','.cpp','.sh'))
    archive=r/('S3-'+v+'-evidence-metadata.tar.gz')
    with tarfile.open(archive,'w:gz') as t:
        for f in sorted(set(files)):t.add(f,arcname=str(f.relative_to(r)),recursive=False)
    index=[dict(relative=str(f.relative_to(r)),bytes=f.stat().st_size,sha256=digest_file(f)) for f in sorted(set(files))]
    (r/('S3-'+v+'-evidence-metadata-index.json')).write_text(json.dumps(dict(files=index,archive=dict(path=str(archive),bytes=archive.stat().st_size,sha256=digest_file(archive))),indent=2))
    assert 'torch' not in sys.modules
    print('S3_FROZEN',len(actuals),len(unique),len(package_maps),len(sources),flush=True)

if __name__=='__main__':main()
