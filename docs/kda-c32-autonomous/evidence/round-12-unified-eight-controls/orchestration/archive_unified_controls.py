from pathlib import Path
import json,sys,tarfile,hashlib
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
sys.path.insert(0,str(s/'scripts/kda_c32_autonomous'));import audit_native_context as audit
for name in ['native-bands2-batch-h4-short-v13','native-bands2-h4-short-v12','native-singlefree-h8-short-v11']:
 assert json.loads((b/name/'result.json').read_text())['precision_pass']
 sys.argv=[str(s/'scripts/kda_c32_autonomous/audit_native_context.py'),'--context',str(tmp/(name+'.pt')),'--output',str(b/name/'audit.json'),'--compact-output',str(tmp/(name+'-compact.pt'))];audit.main()
 sys.argv=[sys.argv[0],'--context',str(tmp/(name+'-compact.pt')),'--output',str(b/name/'compact-audit.json')];audit.main()
accuracy=json.loads((b/'artifacts/native-unified-eight-precision-v10.json').read_text())
folders={Path(r['result']).parent for r in accuracy['rows']}
for p in b.iterdir():
 if p.is_dir() and (p.name.startswith('native-unified-taskonly-') or p.name.startswith('native-bands2') or p.name.startswith('native-singlefree') or p.name in ['native-unified-singlefree-v11','native-unified-bands2-v12','native-unified-h4-bands2-batch-v13']):folders.add(p)
out=tmp/'native-unified-eight-controls-v10-v13-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for p in sorted(folders):tar.add(p,arcname=p.name)
 for p in tmp.iterdir():
  if p.is_dir() and any(p.name.startswith('profile-'+prefix) for prefix in ['native-unified-taskonly-','native-bands2','native-singlefree']):tar.add(p,arcname=p.name)
 for name in ['native-bands2-batch-h4-short-v13','native-bands2-h4-short-v12','native-singlefree-h8-short-v11']:tar.add(tmp/(name+'-compact.pt'),arcname=name+'-compact.pt')
 for p in b.glob('artifacts/*'):
  if p.suffix in ['.json','.log'] and any(p.name.startswith(x) for x in ['native-unified-eight','native-unified-taskonly-','native-bands2','native-singlefree','wu-gamma-']):tar.add(p,arcname='artifacts/'+p.name)
 for name in ['analyze_wu.py','audit_native_context.py']:tar.add(s/'scripts/kda_c32_autonomous'/name,arcname='scripts/'+name)
 for name in ['run_unified_taskonly.py','run_controls_followup.py','run_h4_batch_followup.py','rollup_unified_remote.py','archive_unified_controls.py']:tar.add(tmp/name,arcname='orchestration/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
