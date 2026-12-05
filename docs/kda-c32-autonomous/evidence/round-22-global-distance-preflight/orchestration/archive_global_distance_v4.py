from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
names=['global-wu-h8-b2-distance6-v4','global-wu-h8-b2-distance1-default-control-v4']
rows={n:json.loads((b/n/'map-build.json').read_text()) for n in names}
old=json.loads((b/'global-wu-h8-b2-score-ahead-v3/map-build.json').read_text())
proof=dict(scope='compile and exact default-distance proof only; no distance6 NPU result',
 objects={n:r['objects'] for n,r in rows.items()},distance1_object_equal=rows[names[1]]['objects'][0]['sha256']==old['objects'][0]['sha256'])
assert proof['distance1_object_equal']
p=b/'artifacts/global-wu-distance-preflight-v4.json';assert not p.exists();p.write_text(json.dumps(proof,indent=2)+'\n')
out=tmp/'global-wu-distance6-preflight-v4.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for name in names:tar.add(b/name,arcname=name)
 tar.add(p,arcname=p.name);tar.add(Path('/tmp/archive_global_distance_v4.py'),arcname='orchestration/archive_global_distance_v4.py')
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,distance1_object_equal=proof['distance1_object_equal'])),flush=True)
