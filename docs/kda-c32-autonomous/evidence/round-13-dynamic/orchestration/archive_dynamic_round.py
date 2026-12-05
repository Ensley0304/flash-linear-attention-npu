from pathlib import Path
import json,sys,tarfile,hashlib
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
sys.path.insert(0,str(s/'scripts/kda_c32_autonomous'));import audit_native_context as audit
models=['native-dynamic-h8-c6-short-v14','native-dynamic-h8-c6-short-v15-card0','native-dynamic-h4-b2-c6-short-v15-card0','native-dynamic-h8-c6-cu-odd-v15-card0']
for name in models:
 r=json.loads((b/name/'result.json').read_text());assert r['precision_pass'] and r['reference_output_uint8_equal'] and r['reference_state_uint8_equal']
 sys.argv=[str(s/'scripts/kda_c32_autonomous/audit_native_context.py'),'--context',str(tmp/(name+'.pt')),'--output',str(b/name/'audit.json'),'--compact-output',str(tmp/(name+'-compact.pt'))];audit.main()
 sys.argv=[sys.argv[0],'--context',str(tmp/(name+'-compact.pt')),'--output',str(b/name/'compact-audit.json')];audit.main()
out=tmp/'native-dynamic-v14-v15-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for p in b.iterdir():
  if p.is_dir() and (p.name.startswith('native-dynamic-') or p.name=='native-unified-v10-rebuild-current'):tar.add(p,arcname=p.name)
 for p in tmp.iterdir():
  if p.is_dir() and p.name.startswith('profile-native-dynamic-'):tar.add(p,arcname=p.name)
 for name in models:tar.add(tmp/(name+'-compact.pt'),arcname=name+'-compact.pt')
 tar.add(tmp/'native-dynamic-h8-c6-chunk1-v14.pt',arcname='native-dynamic-h8-c6-chunk1-v14.pt')
 for p in b.glob('artifacts/native-dynamic-*.log'):tar.add(p,arcname='logs/'+p.name)
 tar.add(b/'artifacts/native-v10-current-rebuild-audit.json',arcname='audit/native-v10-current-rebuild-audit.json')
 for name in ['run_dynamic_round.py','run_dynamic_v15_round.py','run_dynamic_v15_card0.py','stop_own_idle_wait.py','audit_rebuilt_v10_remote.py','archive_dynamic_round.py']:tar.add(tmp/name,arcname='orchestration/'+name)
 for name in ['audit_native_context.py','build_native_resident.py','validate_state_map.py']:tar.add(s/'scripts/kda_c32_autonomous'/name,arcname='scripts/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
