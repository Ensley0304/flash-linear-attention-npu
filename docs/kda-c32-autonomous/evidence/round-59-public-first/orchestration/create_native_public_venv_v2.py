from pathlib import Path
import subprocess,json,os
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');old=b/'venv/bin/python';env=b/'native-public-venv-v2';assert not env.exists()
subprocess.run([str(old),'-m','venv','--without-pip',str(env)],check=True)
site=next((env/'lib').glob('python*/site-packages'));roots=[b/'native-public-python-v2',b/'venv/lib/python3.12/site-packages',Path('/root/a3_fla/lib/python3.12/site-packages'),Path('/data/codex-kda-c32-output-lag-20261203/venv-output-lag/lib/python3.12/site-packages')];assert all(p.is_dir() for p in roots)
(site/'native-public-dependencies.pth').write_text(''.join(str(p)+'\n' for p in roots))
probe='import importlib.util,json,sys;print(json.dumps(dict(python=sys.executable,modules={m:importlib.util.find_spec(m).origin for m in ["fla_npu","torch","torch_npu","numpy","atk"]})))'
r=subprocess.check_output([str(env/'bin/python'),'-c',probe],text=True);obj=json.loads(r);assert obj['modules']['fla_npu']==str(roots[0]/'fla_npu/__init__.py');(b/'artifacts/native-public-venv-v2.json').write_text(json.dumps(obj,indent=2)+'\n');print(r)
