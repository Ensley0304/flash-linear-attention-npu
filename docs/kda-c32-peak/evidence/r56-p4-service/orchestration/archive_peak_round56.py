from pathlib import Path
import json,tarfile,hashlib,subprocess
b=Path('/data/codex-kda-c32-peak-a3-20261206');a=b/'artifacts';out=a/'round56-native-p4-control-and-service-v1-evidence.tar.gz';assert not out.exists()
roots=[b/n for n in ('native-b1-cd71-anchor-v1','native-b1-observer-off-anchor-v1','native-b2-p4-control-v1','native-b2-p4-service-observer-v1','native-b2-p4-control-chunk1-v1','native-b2-p4-control-wrap-v1','native-b2-p4-control-short-v1','native-b2-p4-control-task-v1','native-b2-p4-control-task-reverse-v1','native-b2-p4-service-chunk1-v1','native-b2-p4-service-wrap-v1','native-b2-p4-service-short-v1','profile-native-b2-p4-control-task-v1','profile-native-b2-p4-control-task-reverse-v1')]
files=[p for r in roots for p in r.rglob('*') if p.is_file()]
files += [p for p in (b/'contexts').glob('native-b2-p4-*.pt')]
files += [p for p in a.glob('*native-b*-v1*') if p.is_file() and p!=out]
files=sorted(set(files));assert files
manifest={p.relative_to(b).as_posix():dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
mp=a/'round56-file-manifest.json';mp.write_text(json.dumps(manifest,indent=2)+'\n')
with tarfile.open(out,'w:gz') as tf:
 for p in [*files,mp]:tf.add(p,arcname=p.relative_to(b).as_posix())
r=dict(path=str(out),bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),files=len(files),scope='exact compiled objects/frozen source; original controls/observer input+actual tensors; original FP64/mixed receipts, raw profiler/PID guards; diagnostic observer never a speed acceptance')
(a/'round56-archive.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
