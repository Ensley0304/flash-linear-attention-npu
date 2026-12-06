from pathlib import Path
import re,hashlib,tarfile,io,json
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');pkg=b/'native-public-parent-build-v2/fla_npu_linux-aarch64.run';raw=pkg.read_bytes();assert hashlib.sha256(raw).hexdigest()=='1596c5241a150d79ef08be13fcdad50fbb4a9cfea457c8c64b4a0cbd168bbdb6'
head=raw[:100000].decode('utf-8',errors='ignore');skip=int(re.search(r'^skip="(\d+)"',head,re.M).group(1));body=raw.split(b'\n',skip)[skip];out=b/'native-public-payload-v2';assert not out.exists()
with tarfile.open(fileobj=io.BytesIO(body),mode='r:gz') as tf:
 ms=tf.getmembers();print('LINKS',[(x.name,x.linkname) for x in ms if not(x.isfile() or x.isdir())],flush=True)
 assert all(not x.name.startswith('/') and '..' not in Path(x.name).parts and (x.isfile() or x.isdir() or x.issym()) for x in ms)
 out.mkdir();tf.extractall(out,filter='data')
report=dict(run_sha256=hashlib.sha256(raw).hexdigest(),payload=str(out),members=len(ms),extract_only=True,installer_executed=False)
(b/'artifacts/native-public-payload-extract-v2.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));print((out/'install.sh').read_text()[:14000])
