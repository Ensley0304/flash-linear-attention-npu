#!/usr/bin/env python3
"""CPU syntax gate against the installed target SDK; does not run/initialize NPU."""
import argparse,hashlib,json,os,shlex,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
op=Path(__file__).resolve().parents[1]
sdk=Path(os.environ['ASCEND_HOME_PATH'])
include=[sdk/'include',sdk/'include/aclnn',sdk/'include/external',sdk/'include/platform',sdk/'include/experiment/runtime',sdk/'include/experiment/msprof',sdk/'aarch64-linux/include/aclnn']
results=[]
for source in sorted((op/'op_host').rglob('*.cpp')):
 command=['g++','-std=c++17','-fsyntax-only','-DBUILD_OPEN_PROJECT','-D_GLIBCXX_USE_CXX11_ABI=0','-DACLNN_LOG_FMT_CHECK']+['-I'+str(i) for i in include]+[str(source)]
 result=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 (a.output/(source.stem+'.log')).write_text(result.stdout)
 results.append({'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'command':command,'returncode':result.returncode})
 print(source.name,result.returncode,flush=True)
 if result.returncode:
  lines=result.stdout.splitlines();first=next((i for i,line in enumerate(lines) if 'error:' in line),0)
  print('\n'.join(lines[max(0,first-3):first+25])[:11000],flush=True)
(a.output/'result.json').write_text(json.dumps({'sdk':str(sdk),'results':results,'all_pass':all(r['returncode']==0 for r in results),'NPU_launch':False},indent=2))
raise SystemExit(0 if all(r['returncode']==0 for r in results) else 1)
