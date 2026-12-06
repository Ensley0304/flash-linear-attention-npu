from pathlib import Path
import hashlib,json,os,shlex,subprocess
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';spec=json.loads((s/'scripts/kda_c32_autonomous/native_adapter_specs.json').read_text());rows=[]
commands=json.loads((s/'build/compile_commands.json').read_text()) if (s/'build/compile_commands.json').exists() else None
for i,c in enumerate(spec['configs'],1):
 directory=c['directory'];root=s/'fla/ops/ascendc/kda'/directory/'op_kernel';copy=s/'build/binary/ascend910_93/src'/directory/'op_kernel'
 files=[]
 for name in [directory+'.cpp',directory+'_tiling_key.h']:
  p=root/name;q=copy/name;files.append(dict(file=name,source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),copy_sha256=hashlib.sha256(q.read_bytes()).hexdigest() if q.is_file() else None))
 out=Path('/tmp')/(directory+'-key-probe')
 code=Path('/tmp')/(directory+'-key-probe.cpp');code.write_text('#include "'+str(root/(directory+'_tiling_key.h'))+'"\n#include <iostream>\nusing namespace KdaC32Native;\nint main(){std::cout<<GET_TPL_TILING_KEY(uint64_t('+str(i)+'))<<"\\n";}\n')
 if commands:
  entry=next(x for x in commands if x['file'].endswith(directory+'_tiling.cpp'));args=shlex.split(entry['command']);args=[x for x in args if x!='-c'];args[args.index('-o')+1]=str(out);args[args.index(entry['file'])]=str(code)
 else:
  sdk=Path(os.environ['ASCEND_HOME_PATH']);args=['g++','-std=c++17','-I'+str(sdk/'include'),'-I'+str(sdk/'asc/include'),str(code),'-o',str(out)]
 print('COPY',json.dumps(dict(operator=c['op_name'],files=files)),flush=True)
 run=subprocess.run(args,cwd=s,capture_output=True,text=True)
 if run.returncode:raise RuntimeError(run.stderr[:1800])
 value=int(subprocess.check_output([str(out)],text=True).strip());rows.append(dict(operator=c['op_name'],variant=i,host_get_tpl_key=value,files=files))
p=b/'artifacts/native-template-key-and-copy-probe-v1.json';assert not p.exists();p.write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
