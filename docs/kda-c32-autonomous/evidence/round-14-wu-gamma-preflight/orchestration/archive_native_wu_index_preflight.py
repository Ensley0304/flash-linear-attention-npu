from pathlib import Path
import datetime,hashlib,json,tarfile,subprocess
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
builds=[b/'native-wu-gamma-h4-v1',b/'native-wu-gamma-h4-v1-current',b/'native-wu-gamma-h4-v1-index'];objects=[]
for build in builds:
 r=json.loads((build/'map-build.json').read_text());obj=r['objects'][0];assert r['wu_gamma']
 assert hashlib.sha256((build/obj['file']).read_bytes()).hexdigest()==obj['sha256'];objects.append(obj)
assert all(x['sha256']==objects[0]['sha256'] for x in objects)
report=dict(scope='complete W/U+Gamma compiled source preflight only; no accepted NPU precision/performance in this bundle',time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),goal_complete=False,private_only=True,object_sha256=objects[0]['sha256'],comment_only_rebuild_byte_identical=True,precision_status='pending, see separate NPU runs',occupancy=subprocess.check_output(['npu-smi','info','-t','proc-mem','-i','0','-c','0'],text=True))
(b/'artifacts/native-wu-preflight-v1-index.json').write_text(json.dumps(report,indent=2)+'\n')
out=tmp/'native-wu-gamma-preflight-v1-index-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for build in builds:tar.add(build,arcname=build.name)
 for p in b.glob('artifacts/*.json'):
  if p.name.startswith(('native-wu-preflight-','audit-native-wu-layout-','wu-gamma-')):tar.add(p,arcname='artifacts/'+p.name)
 for name in ['build_native_resident.py','validate_state_map.py','audit_native_context.py','analyze_wu.py']:tar.add(s/'scripts/kda_c32_autonomous'/name,arcname='scripts/'+name)
 for name in ['run_native_wu_round.py','archive_native_wu_index_preflight.py']:tar.add(tmp/name,arcname='orchestration/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
