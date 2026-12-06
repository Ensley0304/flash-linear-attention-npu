from pathlib import Path
import subprocess,os,json,hashlib,zipfile,csv,io,base64
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');r=json.loads((b/'artifacts/native-wheel-v4.json').read_text());w=Path(r['path']);assert hashlib.sha256(w.read_bytes()).hexdigest()==r['sha256'];proof=json.loads((b/'native-public-parent-build-v4b/build-proof.json').read_text())
with zipfile.ZipFile(w) as z:
 record=next(x for x in z.namelist() if x.endswith('.dist-info/RECORD'));records=list(csv.reader(io.StringIO(z.read(record).decode())))
 for name,hashed,size in records:
  assert not name.startswith('/') and '..' not in Path(name).parts
  if hashed:
   payload=z.read(name);assert len(payload)==int(size);alg,digest=hashed.split('=',1);assert alg=='sha256' and base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode().rstrip('=')==digest
 matched=[]
 for cfg in proof['objects']:
  found=[n for n in z.namelist() if n.endswith('.o') and hashlib.sha256(z.read(n)).hexdigest()==cfg['sha256']];assert len(found)==1;(matched.append(dict(config=cfg['config'],wheel_path=found[0],sha256=cfg['sha256'])))
 py_names=[n for n in z.namelist() if n.endswith('fla_npu/ops/ascendc/_stable.py')];assert len(py_names)==1;py=z.read(py_names[0]);assert hashlib.sha256(py).hexdigest()=='73a0fd004f2e858063541b52f14276af9c03ecccec5d2482d13c7b5a44ad38d4' and b'is_a3_c32' in py
venv=b/'native-public-venv-v4';assert not venv.exists();subprocess.run([str(b/'venv/bin/python'),'-m','venv','--without-pip',str(venv)],check=True);site=next((venv/'lib').glob('python*/site-packages'))
roots=[Path('/root/a3_fla/lib/python3.12/site-packages'),b/'venv/lib/python3.12/site-packages',Path('/data/codex-kda-c32-output-lag-20261203/venv-output-lag/lib/python3.12/site-packages')]
(site/'00-native-dependencies.pth').write_text(''.join(str(p)+'\n' for p in roots))
command=[str(b/'venv/bin/python'),'-m','pip','--python',str(venv/'bin/python'),'install','--no-index','--no-deps','--no-cache-dir',str(w)]
with (b/'artifacts/native-wheel-install-v4.log').open('w') as f:subprocess.run(command,cwd=b,stdout=f,stderr=subprocess.STDOUT,check=True)
package=site/'fla_npu';assert package.is_dir();installed=[]
for cfg in proof['objects']:
 matches=[p for p in package.rglob('*.o') if hashlib.sha256(p.read_bytes()).hexdigest()==cfg['sha256']];assert len(matches)==1;installed.append(dict(config=cfg['config'],path=str(matches[0]),sha256=cfg['sha256']))
old=json.loads((b/'artifacts/native-private-install-v2.json').read_text());assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in old['shared_critical_sha256'].items())
report=dict(scope='normal pip --python into task-only venv; canonical Python/Stable plus all seven current standard CANN objects',wheel=r,RECORD_hashes_verified=sum(bool(x[1]) for x in records),objects=installed,package=str(package),python=str(venv/'bin/python'),shared_critical_unchanged=True)
(b/'artifacts/native-wheel-installed-v4.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
