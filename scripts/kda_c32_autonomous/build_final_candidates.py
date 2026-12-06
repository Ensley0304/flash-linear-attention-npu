#!/usr/bin/env python3
"""Rebuild the seven selected complete candidates from current canonical source.

Frozen receipts supply compiler flags, never compiled source or products. Each
configuration gets its own directory; equal historical case keys do not alias
different kernel families. This is the direct-validation artifact, not an OPP.
"""
import argparse,copy,hashlib,json,os,shutil,subprocess
from pathlib import Path
from selected_contract import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('use a new output directory')
    spec_path=ROOT/'docs/kda-c32-autonomous/final-candidate-builds.json'
    spec=json.loads(spec_path.read_text(encoding='utf-8'))
    sdk=Path(os.environ['ASCEND_HOME_PATH'])
    a.output.mkdir(parents=True)
    paths=list((ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22').glob('*.h'))
    paths+=list((ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22').glob('*.inc'))
    index=[]
    for config in spec['configs']:
        original=json.loads((spec_path.parent/config['receipt']).read_text(encoding='utf-8'))
        receipt=copy.deepcopy(original);item=receipt['objects'][0]
        out=a.output/config['id'];out.mkdir()
        command=item['command'][:]
        for i,arg in enumerate(command):
            if arg.startswith('-I/usr/local/Ascend/'):
                marker=next(x for x in ('/aarch64-linux/','/asc') if x in arg)
                command[i]='-I'+str(sdk)+arg[arg.index(marker):]
        command[command.index('-o')+1]=str(out/item['file'])
        source=ROOT/command[command.index('-c')+1]
        with (out/'compile.log').open('w') as log:
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        item.update(command=command,sha256=hashlib.sha256((out/item['file']).read_bytes()).hexdigest())
        current_paths=paths+[source,Path(__file__).resolve(),spec_path]
        receipt['sources']={x.relative_to(ROOT).as_posix():hashlib.sha256(x.read_bytes()).hexdigest() for x in current_paths}
        for path in current_paths:
            dest=out/'sources'/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
        receipt.update(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
            final_build_config=config['id'],final_cases=config['cases'],
            measured_object_sha256=config['measured_object_sha256'],
            byte_equal_measured_object=item['sha256']==config['measured_object_sha256'])
        (out/'map-build.json').write_text(json.dumps(receipt,indent=2)+'\n')
        index.append(dict(id=config['id'],cases=config['cases'],receipt=str(out/'map-build.json'),
            object_sha256=item['sha256'],byte_equal_measured_object=receipt['byte_equal_measured_object']))
        print(json.dumps(index[-1]),flush=True)
    (a.output/'final-build-index.json').write_text(json.dumps(dict(configs=index,goal_complete=False),indent=2)+'\n')


if __name__=='__main__':main()
