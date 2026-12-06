from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205');s=b/'source'
old=json.loads((b/'native-single-free-repeat-ginput-h8-v1/map-build.json').read_text());off=json.loads((b/'native-preindex-off-control-h8-v1/map-build.json').read_text());assert old['objects'][0]['sha256']==off['objects'][0]['sha256']
out=tmp/'native-gate-preindex-preflight-v1-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for name in ['native-gate-preindex-h8-v1','native-preindex-off-control-h8-v1']:tar.add(b/name,arcname=name)
 tar.add(b/'artifacts/native-owner-head-cpu-v1.log',arcname='artifacts/native-owner-head-cpu-v1.log')
 for name in ['chunk_kda_c32_native_owner_head_cpu.cpp']:tar.add(s/'tests/compile'/name,arcname='tools/'+name)
 for name in ['build_native_resident.py','validate_state_map.py','audit_native_context.py']:tar.add(s/'scripts/kda_c32_autonomous'/name,arcname='tools/'+name)
 for name in ['run_native_preindex_v1.py','archive_preindex_preflight.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,off_object_uint8_equal=True,cpu_owner_jobs=45056)),flush=True)
