from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
names=['global-wu-h8-b2-score-ahead-v2','global-wu-h8-b2-score-ahead-v2-index','global-wu-h8-b2-score-ahead-default-control','global-wu-h8-b2-score-ahead-v3','global-wu-h8-b2-score-ahead-default-control-v3']
rows={n:json.loads((b/n/'map-build.json').read_text()) for n in names}
old=json.loads((b/'global-wu-h8-b2-v1/map-build.json').read_text())
proof=dict(scope='compile and exact default-control proof only; no candidate NPU result',builds={n:r['objects'] for n,r in rows.items()},
 retired_v2_default_off_object_equal=rows[names[2]]['objects'][0]['sha256']==old['objects'][0]['sha256'],
 default_off_object_equal=rows[names[4]]['objects'][0]['sha256']==old['objects'][0]['sha256'],
 ahead_rebuild_equal=rows[names[0]]['objects'][0]['sha256']==rows[names[1]]['objects'][0]['sha256'])
assert proof['default_off_object_equal']
p=b/'artifacts/global-wu-preflight-v2.json';assert not p.exists();p.write_text(json.dumps(proof,indent=2)+'\n')
out=tmp/'global-wu-score-ahead-preflight-v3.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for name in names:tar.add(b/name,arcname=name)
 tar.add(p,arcname=p.name);tar.add(Path('/tmp/archive_global_preflight_v2.py'),arcname='orchestration/archive_global_preflight_v2.py')
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,default_off_object_equal=proof['default_off_object_equal'],ahead_rebuild_equal=proof['ahead_rebuild_equal'])),flush=True)
