#!/usr/bin/env python3
"""CPU-only source/build/wheel/runtime and actual-storage closure for an A2 batch."""
import argparse,base64,csv,hashlib,io,json,subprocess,sys,tarfile,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scripts/kda_c32_autonomous'))
from index_tensor_storages import inspect,digest_file

def main():
    p=argparse.ArgumentParser()
    for k in ('root','batch','wheel','sdk-key-text'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--matrix',type=Path)
    a=p.parse_args();r=a.root;source=r/'source'
    matrix_path=a.matrix or source/'experimental/ops/flash_kda_fwd_c32/tests/migration-14-cases.json'
    verification={};installed=r/'venv/lib/python3.10/site-packages'
    with zipfile.ZipFile(a.wheel) as z:
        record,= [n for n in z.namelist() if n.endswith('.dist-info/RECORD')]
        rows=list(csv.reader(io.StringIO(z.read(record).decode())));hashed=0
        for name,digest,size in rows:
            if not digest:continue
            data=z.read(name);h=hashlib.sha256(data).hexdigest();assert len(data)==int(size)
            assert digest=='sha256='+base64.urlsafe_b64encode(bytes.fromhex(h)).rstrip(b'=').decode()
            assert digest_file(installed/name)==h,name
            verification[name]=h;hashed+=1
        objects={n:h for n,h in verification.items() if n.endswith('.o')};assert len(objects)==1
    keys=[list(map(int,line.split())) for line in a.sdk_key_text.read_text().splitlines()];assert len(keys)==28
    wheel=dict(path=str(a.wheel),bytes=a.wheel.stat().st_size,sha256=digest_file(a.wheel),RECORD_rows=len(rows),RECORD_hashed_rows=hashed,all_hashed_RECORD_and_installed_members_verified=True,packed_ELF_objects=objects,actual_SDK_macro_values=keys,NPU_context=False)
    keymap=r/'actual-sdk-key-map.json';keymap.write_text(json.dumps(wheel,indent=2))
    subprocess.run([sys.executable,str(Path(__file__).with_name('analyze_a2_functional.py')),'--batch',str(a.batch),'--matrix',str(matrix_path),'--sdk-key-map',str(keymap),'--output',str(a.batch/'analysis')],check=True)
    matrix=json.loads(matrix_path.read_text());cases=[];banks={};maps={}
    for c in matrix:
        result=a.batch/'cases'/c['id']/'result.json';d=json.loads(result.read_text());actual=inspect(result.with_name('actual.pt'))
        assert actual['file_sha256']==d['actual_file_sha256']
        t=next(t for t in actual['tensors'] if t['key']=='actual_output');assert t['logical_sha256']==d['actual_sha256']
        bank=d['A2_bank'];path=bank['A2_bank']
        if path not in banks:banks[path]=inspect(path)
        b=banks[path];assert b['file_sha256']==bank['A2_file_sha256']
        tensors={t['key']:t for t in b['tensors']}
        for i,n in enumerate(('q','k','v','g','beta','alog','dt')):assert tensors['raw_inputs.'+str(i)]['logical_sha256']==d['input_sha256'][n]==bank['input_sha256'][n]
        for path,h in d['mapped_libraries'].items():
            if '/site-packages/fla_npu_experimental/' in path:
                rel='fla_npu_experimental/'+path.split('/site-packages/fla_npu_experimental/',1)[1]
                assert digest_file(path)==h==verification[rel];maps[path]=h
        cases.append(dict(case=c['id'],actual=actual,A2_bank=bank,original_FP64_reference=d['original_FP64_reference'],actual_NPU_input_sha256=d['input_sha256']))
        print('A2_ACTUAL_STORAGE_INDEXED',c['id'],flush=True)
    (r/'actual-storage-index.json').write_text(json.dumps(dict(cases=cases,banks=banks,all_actual_and_input_bytes_verified=True,original_FP64_is_reference_on_A3=True,no_torch_import=True,NPU_context=False),indent=2))
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip();tracked=[]
    names=subprocess.check_output(['git','ls-files','-z','experimental','common','cmake','torch_custom/fla_npu/csrc','CMakeLists.txt'],cwd=source).decode().split(chr(0))
    for name in filter(None,names):
        path=source/name
        if not path.is_file():continue
        blob=subprocess.check_output(['git','show',head+':'+name],cwd=source);h=digest_file(path);assert h==hashlib.sha256(blob).hexdigest(),name
        tracked.append(dict(path=name,bytes=path.stat().st_size,sha256=h))
    matches=[]
    for path in (source/'build').rglob('*.o'):
        h=digest_file(path)
        if h in objects.values():matches.append(dict(path=str(path),bytes=path.stat().st_size,sha256=h))
    assert matches
    archive=r/'build-inputs.tar.gz'
    if not archive.exists():
        with tarfile.open(archive,'w:gz') as t:
            for name in ('build','build_out'):t.add(source/name,arcname=name)
    binding=dict(source_commit=head,tracked_source_bytes_equal_Git=tracked,production_tracked_diff=subprocess.check_output(['git','diff','--name-only'],cwd=source,text=True).splitlines(),wheel=wheel,packed_ELF_build_matches=matches,actual_mapped_package_libraries=maps,build_archive=dict(path=str(archive),sha256=digest_file(archive),bytes=archive.stat().st_size),NPU_context=False)
    (r/'source-build-package-binding.json').write_text(json.dumps(binding,indent=2))
    files=[]
    for name in (a.batch.name,'smoke-t1-v1','host-preflight-v1'):
        folder=r/name
        if folder.exists():files.extend(f for f in folder.rglob('*') if f.is_file() and f.suffix in ('.json','.csv','.log','.txt','.py','.sh'))
    files.extend(f for f in r.iterdir() if f.is_file() and f.suffix in ('.json','.log','.sh','.cpp','.txt'))
    evidence=r/'evidence-metadata.tar.gz'
    with tarfile.open(evidence,'w:gz') as t:
        for f in sorted(set(files)):t.add(f,arcname=str(f.relative_to(r)),recursive=False)
    index=[dict(relative=str(f.relative_to(r)),bytes=f.stat().st_size,sha256=digest_file(f)) for f in sorted(set(files))]
    (r/'evidence-metadata-index.json').write_text(json.dumps(dict(files=index,archive=dict(path=str(evidence),bytes=evidence.stat().st_size,sha256=digest_file(evidence))),indent=2))
    assert 'torch' not in sys.modules
    print('A2_FROZEN',len(cases),len(banks),len(tracked),len(maps),flush=True)
if __name__=='__main__':main()
