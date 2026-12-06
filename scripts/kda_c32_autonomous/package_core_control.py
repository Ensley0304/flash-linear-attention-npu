#!/usr/bin/env python3
"""Create a private standard wheel; verify frozen35 and14 two-key Core objects."""
import argparse,base64,csv,hashlib,io,json,os,subprocess,zipfile
from pathlib import Path
from selected_contract import ROOT

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def installed_name(name):
    # Wheel .data/purelib is relocated by pip; its distribution/version prefix
    # is not part of the installed payload identity.
    return name.split('.data/purelib/',1)[1] if '.data/purelib/' in name else name
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('output','run','prior-wheel','builder-python','dependency-python','shared-proof'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--existing-wheel',type=Path)
    a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    shared=json.loads(a.shared_proof.read_text())['shared_critical_sha256']
    assert all(sha(k)==v for k,v in shared.items())
    build=a.output/'wheel-build';dist=a.output/'dist';dist.mkdir();venv=a.output/'venv'
    wrapper=a.output/'installer.run'
    wrapper.write_text('#!/bin/bash\nset -e\ntask_tmp=$(mktemp -d /tmp/codex-kda-core-run.XXXXXXXX)\nexport TMPDIR="$task_tmp"\nexec bash '+str(a.run)+' "$@"\n');wrapper.chmod(0o700)
    command=[str(a.builder_python),str(ROOT/'setup.py'),'build','--build-base',str(build),
        'build_py','--opp-run',str(wrapper),'bdist_wheel','--dist-dir',str(dist)]
    env=dict(os.environ,FLA_NPU_SOC='ascend910_93',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    (a.output/'command.json').write_text(json.dumps(dict(command=command,run_sha256=sha(a.run)),indent=2)+'\n')
    if a.existing_wheel is None:
        with (a.output/'package.log').open('w') as f:
            subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1200)
        wheels=list(dist.glob('*.whl'));assert len(wheels)==1;wheel=wheels[0]
    else:
        wheel=a.existing_wheel.resolve();assert wheel.is_file()
        (a.output/'reused-wheel.json').write_text(json.dumps(dict(path=str(wheel),sha256=sha(wheel)),indent=2)+'\n')
    with zipfile.ZipFile(wheel) as z,zipfile.ZipFile(a.prior_wheel) as old:
        record=next(n for n in z.namelist() if n.endswith('.dist-info/RECORD'))
        records=list(csv.reader(io.StringIO(z.read(record).decode())))
        for name,hashed,size in records:
            assert not name.startswith('/') and '..' not in Path(name).parts
            if hashed:
                data=z.read(name);alg,digest=hashed.split('=',1)
                assert alg=='sha256' and len(data)==int(size)
                assert base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')==digest
        old_members=[n for n in old.namelist() if n.endswith('.o')];new_members=[n for n in z.namelist() if n.endswith('.o')]
        oldobjects={installed_name(n):hashlib.sha256(old.read(n)).hexdigest() for n in old_members}
        objects={installed_name(n):hashlib.sha256(z.read(n)).hexdigest() for n in new_members}
        assert len(old_members)==len(oldobjects) and len(new_members)==len(objects)
        assert len(oldobjects)==35 and len(objects)==49
        assert all(objects.get(n)==v for n,v in oldobjects.items()),'frozen35 device objects changed'
        info_name=next(n for n in z.namelist() if n.endswith('aic-ascend910_93-ops-info.json'))
        info=json.loads(z.read(info_name))
        index_name=next(n for n in z.namelist() if n.endswith('/binary_info_config.json'));index=z.read(index_name).decode()
        specs=json.loads((ROOT/'scripts/kda_c32_autonomous/native_adapter_specs.json').read_text())['configs']
        for row in specs:
            for name in (row['op_name'],row['op_name'].replace('KdaC32','KdaC32Core',1)):
                assert name in info and name in index
        kernel_records=[]
        for row in specs:
            directory=row['directory'].replace('kda_c32_','kda_c32_core_',1)
            paths=[n for n in z.namelist() if '/'+directory+'/' in n and n.endswith('.json')]
            metadata_records=[]
            for name in paths:
                value=json.loads(z.read(name))
                if 'kernelList' in value:metadata_records.append((name,value))
            assert len(metadata_records)==1,(directory,paths)
            name,value=metadata_records[0]
            assert value['coreType']=='MIX' and {v['tilingKey'] for v in value['kernelList']}=={0,256}
            assert all(v['taskRation']=='1:2' and v['crossCoreSync']==1 for v in value['kernelList'])
            kernel_records.append(dict(metadata=name,metadata_sha256=hashlib.sha256(z.read(name)).hexdigest(),
                kernelList=value['kernelList'],registered20_key=0,registered24_key=256))
    subprocess.run([str(a.dependency_python),'-m','venv','--without-pip',str(venv)],check=True,timeout=60)
    site=next((venv/'lib').glob('python*/site-packages'))
    roots=[Path('/root/a3_fla/lib/python3.12/site-packages'),
        a.dependency_python.parent.parent/'lib/python3.12/site-packages',
        Path('/data/codex-kda-c32-output-lag-20261203/venv-output-lag/lib/python3.12/site-packages')]
    assert all(r.is_dir() for r in roots)
    (site/'00-core-dependencies.pth').write_text(''.join(str(r)+'\n' for r in roots))
    install=[str(a.dependency_python),'-m','pip','--python',str(venv/'bin/python'),'install',
        '--ignore-installed','--no-index','--no-deps','--no-cache-dir',str(wheel)]
    with (a.output/'install.log').open('w') as f:
        subprocess.run(install,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=300)
    package=site/'fla_npu';assert package.is_dir()
    installed={p.relative_to(site).as_posix():sha(p) for p in package.rglob('*.o')}
    assert installed==objects
    assert all(sha(k)==v for k,v in shared.items())
    report=dict(run=str(a.run),run_sha256=sha(a.run),wheel=str(wheel),wheel_sha256=sha(wheel),
        wheel_bytes=wheel.stat().st_size,RECORD_hashes_verified=sum(bool(r[1]) for r in records),
        objects=objects,frozen35_byte_equal=True,new_device_objects=14,new_compiled_plan_instances=28,
        kernel_records=kernel_records,real24_device_test=False,
        package=str(package),python=str(venv/'bin/python'),shared_critical_unchanged=True,
        source_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
    (a.output/'package-proof.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('wheel_sha256','frozen35_byte_equal','new_device_objects','package')}),flush=True)
if __name__=='__main__':main()
