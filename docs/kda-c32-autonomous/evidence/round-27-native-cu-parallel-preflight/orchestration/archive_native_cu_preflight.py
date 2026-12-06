from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
names=['native-cu-parallel-h4-batch-v1','native-cu-h4-batch-control-v1']
candidate=json.loads((b/names[0]/'map-build.json').read_text());assert candidate['cu_parallel'] and candidate['workspace_bytes']==10453760
out=tmp/'native-cu-parallel-preflight-v1.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for name in names:tar.add(b/name,arcname=name)
 for name in ['build_native_resident.py','validate_state_map.py','audit_native_context.py']:tar.add(b/'source/scripts/kda_c32_autonomous'/name,arcname='tools/'+name)
 for name in ['run_native_cu_parallel_v1.py','archive_native_cu_preflight.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
 tar.add(b/'artifacts/cu-schedule-cpu-current-v1.json',arcname='cpu/cu-schedule-cpu-current-v1.json')
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,workspace_bytes=candidate['workspace_bytes'],npu_result=False)),flush=True)
