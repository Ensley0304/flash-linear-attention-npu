#!/usr/bin/env python3
"""Read-only SDK/compiler/Python identities; never import torch or initialize NPU."""
import argparse,importlib.metadata,json,os,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'scripts/kda_c32_autonomous'))
from index_tensor_storages import digest_file

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False)
    sdk=Path(os.environ['ASCEND_HOME_PATH']);headers=[];tools={}
    for name in ['acl/acl_rt.h','aclnn/opdev/op_executor.h','aclnn/opdev/op_dfx.h','aclnn/opdev/tensor_view_utils.h','op_common/log/log.h','ascendc/host_api/tiling/template_argument.h']:
        f=sdk/'include'/name
        if not f.exists():f=sdk/'aarch64-linux/include'/name
        assert f.is_file(),str(f)
        target=a.output/'headers'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,target)
        headers.append(dict(path=str(f),copied=str(target),sha256=digest_file(f)))
    for name in ['g++','ccec','msprof']:
        f=Path(shutil.which(name)).resolve();r=subprocess.run([str(f),'--version'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=20)
        (a.output/(name+'-version.txt')).write_text(r.stdout)
        tools[name]=dict(path=str(f),sha256=digest_file(f),returncode=r.returncode,version=r.stdout)
    packages={}
    for name in ['torch','torch-npu','numpy','setuptools','wheel','packaging']:
        try:d=importlib.metadata.distribution(name);packages[name]=dict(version=d.version,location=str(d.locate_file('')))
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    libraries=[]
    for name in ['libascendcl.so','libnnopbase.so','libhccl.so']:
        f=sdk/'lib64'/name
        if f.is_file():libraries.append(dict(path=str(f),resolved=str(f.resolve()),sha256=digest_file(f)))
    report=dict(identity={n:subprocess.check_output([n],text=True).strip() for n in ['hostname','whoami','pwd']},python=sys.version,python_executable=sys.executable,python_realpath=str(Path(sys.executable).resolve()),packages=packages,SDK=str(sdk),headers=headers,tools=tools,libraries=libraries,no_torch_import=True,NPU_context=False)
    assert 'torch' not in sys.modules
    (a.output/'toolchain.json').write_text(json.dumps(report,indent=2));print('A2_CPU_TOOLCHAIN_CAPTURED',flush=True)
if __name__=='__main__':main()
