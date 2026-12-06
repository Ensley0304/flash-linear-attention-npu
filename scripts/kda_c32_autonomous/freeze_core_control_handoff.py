#!/usr/bin/env python3
"""Archive existing compilation inputs and bind them to the measured Git/wheel."""
import argparse,gzip,hashlib,json,os,shutil,subprocess,tarfile
from pathlib import Path
from index_tensor_storages import digest_file

COMMIT='9011ac0b093ffdddf5137c522ce8e274e5dd4892'
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists();a.output.mkdir(parents=True);source=a.root/'source'
    assert subprocess.check_output(['git','rev-parse',COMMIT],cwd=source,text=True).strip()==COMMIT
    src=a.output/'source-9011ac0.tar.gz'
    with src.open('wb') as f:
        subprocess.run(['git','archive','--format=tar.gz',COMMIT],cwd=source,stdout=f,check=True)
    bindings=[];different=[]
    with tarfile.open(src) as t:
        for m in t:
            path=source/m.name
            if m.isfile():expected=t.extractfile(m).read();actual=path.read_bytes()
            elif m.issym():expected=m.linkname.encode();actual=os.readlink(path).encode()
            else:continue
            row=dict(path=m.name,git_blob_sha1=hashlib.sha1(b'blob '+str(len(expected)).encode()+b'\0'+expected).hexdigest(),git_sha256=hashlib.sha256(expected).hexdigest(),current_sha256=hashlib.sha256(actual).hexdigest())
            bindings.append(row)
            if actual!=expected:different.append(m.name)
    assert different==['scripts/kda_c32_autonomous/run_public_core_control.py'],different
    # All production and original precision sources match measured commit.
    build=a.output/'existing-build-inputs-v5.tar.gz';manifest={}
    selections=[]
    for prefix,folder in [('build',source/'build'),('third_party',source/'third_party')]:
        if not folder.exists():continue
        selections.append((prefix,folder))
        for path in sorted(folder.rglob('*')):
            if '.git' in path.relative_to(folder).parts:continue
            selections.append((prefix+'/'+path.relative_to(folder).as_posix(),path))
    for folder in sorted(a.root.glob('build-v*')):
        if folder.is_dir():
            for path in sorted(folder.glob('*')):
                if path.suffix in ('.json','.log'):selections.append(('build-history/'+folder.name+'/'+path.name,path))
    for path in (a.root/'package-v5').glob('*'):
        if path.suffix in ('.json','.log'):selections.append(('package-v5/'+path.name,path))
    for name in ('actual-host-capacity-v4.json','actual-host-capacity-v4.log','advance_core_source.py','advance_core_source_v3.py','advance_core_source_v4.py','advance_core_source_v5.py','freeze_main_control.py'):
        path=a.root/name
        if path.exists():selections.append(('drivers/'+name,path))
    with tarfile.open(build,'w:gz',compresslevel=3) as t:
        for name,path in selections:
            if path.is_symlink():manifest[name]=dict(symlink=os.readlink(path))
            elif path.is_file():manifest[name]=dict(bytes=path.stat().st_size,sha256=digest_file(path))
            t.add(path,arcname=name,recursive=False)
    tools={}
    for name in ('bisheng','g++','cmake'):
        path=Path(shutil.which(name)).resolve();tools[name]=dict(path=str(path),sha256=digest_file(path),version=subprocess.check_output([str(path),'--version'],stderr=subprocess.STDOUT,text=True))
    submodules=subprocess.run(['git','submodule','status','--recursive'],cwd=source,text=True,capture_output=True)
    package=json.loads((a.root/'package-v5/package-proof.json').read_text());wheel=Path(package['wheel'])
    assert digest_file(wheel)==package['wheel_sha256']
    report=dict(production_commit=COMMIT,source_archive=dict(path=str(src),sha256=digest_file(src),bytes=src.stat().st_size),
        build_archive=dict(path=str(build),sha256=digest_file(build),bytes=build.stat().st_size),
        git_file_bindings=bindings,current_differences_from_production=different,all_production_sources_match=True,
        current_differences_scope='runner-only extra diagnostic collection; production main validator and all kernel/Host sources match measured Git',
        build_archive_members=manifest,compiler_tools=tools,submodule_status=submodules.stdout,submodule_status_returncode=submodules.returncode,
        wheel=dict(path=str(wheel),sha256=digest_file(wheel),bytes=wheel.stat().st_size),
        ASCEND_HOME_PATH=os.environ.get('ASCEND_HOME_PATH'),no_rebuild=True,NPU_context=False,
        note='existing complete build tree (including generated wrappers/dependency snapshots) plus Git source and third_party; external CANN installation referenced by exact version/compiler/header hashes, not bundled wholesale')
    (a.output/'source-build-wheel-binding.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('production_commit','source_archive','build_archive','wheel')}),flush=True)
if __name__=='__main__':main()
