from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
names=['global-wu-h8-b2-opportunistic-v6','global-wu-h8-b1-opportunistic-v6','global-wu-h4-b2-opportunistic-v6','global-wu-h8-b2-opportunistic-off-control-v6','global-wu-h8-b1-distance2-v5','global-wu-h4-b2-distance1-v5']
rows={n:json.loads((b/n/'map-build.json').read_text()) for n in names}
old=json.loads((b/'global-wu-h8-b2-distance6-v4/map-build.json').read_text())
proof=dict(scope='actual compilation and unchanged default only; no opportunistic NPU result',
 objects={n:r['objects'] for n,r in rows.items()},default_off_object_equal=rows[names[3]]['objects'][0]['sha256']==old['objects'][0]['sha256'])
assert proof['default_off_object_equal']
p=b/'artifacts/global-wu-opportunistic-preflight-v6.json';assert not p.exists();p.write_text(json.dumps(proof,indent=2)+'\n')
out=tmp/'global-wu-opportunistic-preflight-v6.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for name in names:tar.add(b/name,arcname=name)
 tar.add(p,arcname=p.name);tar.add(Path('/tmp/archive_global_opportunistic_preflight.py'),arcname='orchestration/archive_global_opportunistic_preflight.py')
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,default_off_object_equal=proof['default_off_object_equal'])),flush=True)
