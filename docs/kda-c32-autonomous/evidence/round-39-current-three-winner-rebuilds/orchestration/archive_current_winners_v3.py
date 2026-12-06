from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
pairs=[('native-cu-parallel-h4-batch-v1','native-cu-parallel-h4-current-index-v3'),('native-cu-parallel-h4-long-batch-v1','native-cu-parallel-h4-long-current-index-v3'),('native-cu-cube-corr-h8-v1','native-cu-cube-corr-h8-current-index-v2')]
proof=dict(scope='all three repeated-target current rebuilds; unchanged measured binaries after default-off repeat-scan addition',goal_complete=False,objects=[])
for original,current in pairs:
 x=json.loads((b/original/'map-build.json').read_text());y=json.loads((b/current/'map-build.json').read_text());assert x['objects'][0]['sha256']==y['objects'][0]['sha256']
 proof['objects'].append(dict(original=original,current=current,sha256=x['objects'][0]['sha256'],byte_equal=True))
out=tmp/'native-current-three-winners-v3-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for original,current in pairs:tar.add(b/current,arcname=current)
 p=b/'artifacts/native-current-three-winners-v3.json';assert not p.exists();p.write_text(json.dumps(proof,indent=2)+'\n');tar.add(p,arcname='artifacts/'+p.name)
 for name in ['audit_native_context.py','validate_state_map.py','build_native_resident.py']:tar.add(b/'source/scripts/kda_c32_autonomous'/name,arcname='tools/'+name)
 tar.add(Path('/tmp/archive_current_winners_v3.py'),arcname='orchestration/archive_current_winners_v3.py')
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,current_repeated_targets_byte_equal=3)),flush=True)
