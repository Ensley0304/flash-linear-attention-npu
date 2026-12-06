#!/usr/bin/env python3
"""Compile independent off/trace full-forward diagnostics; never replace v5."""
import argparse,hashlib,json,os,subprocess
from pathlib import Path
from selected_contract import ROOT
from generate_role_probe import generate,OUT,SOURCE
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists();a.output.mkdir(parents=True)
    assert (OUT/'role_cu_cube_corr.h').read_bytes()==generate().encode()
    sdk=Path(os.environ['ASCEND_HOME_PATH'])
    row=next(r for r in json.loads((ROOT/'scripts/kda_c32_autonomous/native_adapter_specs.json').read_text())['configs'] if r['id']=='h8-cu-long')
    includes=['-I'+str(sdk/s) for s in ('asc','asc/include','asc/include/basic_api','aarch64-linux/ascendc/include/highlevel_api')]
    includes+=['-I'+str(SOURCE.parent),'-I'+str(OUT)]
    records=[]
    for trace in (False,True):
        name='trace' if trace else 'off';entry='kda_c32_role_'+name;binary=a.output/(name+'.o')
        command=['bisheng','-xcce','-std=c++17','-O2','--cce-aicore-arch=dav-c220','--cce-aicore-only','--cce-auto-sync=off']+includes
        command+=['-D'+v for v in row['defines']]+['-DROLE_TRACE='+str(trace).lower(),'-DROLE_ENTRY='+entry,
            '-c',str(OUT/'role_probe.cpp'),'-o',str(binary)]
        with (a.output/(name+'.log')).open('w') as f:
            result=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        assert result.returncode==0,str(a.output/(name+'.log'))
        records.append(dict(mode=name,entry=entry,path=str(binary),sha256=sha(binary),command=command))
    bridge=a.output/'librole_probe.so'
    command=['g++','-std=c++17','-O2','-shared','-fPIC',str(OUT/'role_probe_acl.cpp'),
        '-I'+str(sdk/'include'),'-L'+str(sdk/'lib64'),'-lascendcl','-o',str(bridge)]
    with (a.output/'bridge.log').open('w') as f:
        subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    paths=[SOURCE,*OUT.glob('*'),Path(__file__).resolve(),ROOT/'scripts/kda_c32_autonomous/generate_role_probe.py']
    report=dict(scope='independent full H8/128K CU off/trace; production v5 untouched; NPU validation pending',
        objects=records,bridge=dict(path=str(bridge),sha256=sha(bridge),command=command),
        source_files={str(p.relative_to(ROOT)):sha(p) for p in paths if p.is_file()},
        production_source_sha256=sha(SOURCE),shared_geometry='KdaC32Native::MakeConfig plus KdaC32Core::Select',
        parameters=14,hardware_sync_base=True,precomputed_factors=False,real24_device_test=False)
    (a.output/'build-proof.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(objects=[{k:r[k] for k in ('mode','entry','sha256')} for r in records],bridge_sha256=sha(bridge))),flush=True)
if __name__=='__main__':main()
