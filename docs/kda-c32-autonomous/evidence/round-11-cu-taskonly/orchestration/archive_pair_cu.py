from pathlib import Path
import json,sys,tarfile,hashlib
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
sys.path.insert(0,str(s/'scripts/kda_c32_autonomous'));import audit_native_context as audit
models=['native-pair-h8-short-v1','native-pair-h8-wave-short-v2','native-pair-h8-bands2-wave-short-v3','native-pair-h4-short-v1','native-resident-h8-vpack-short-v9','native-unified-h8-varlen-short-v10']
for name in models:
 result=json.loads((b/name/'result.json').read_text());assert result['precision_pass'] and result['poison_equal'] and result['finite']
 sys.argv=[str(s/'scripts/kda_c32_autonomous/audit_native_context.py'),'--context',str(tmp/(name+'.pt')),'--output',str(b/name/'audit.json'),'--compact-output',str(tmp/(name+'-compact.pt'))]
 audit.main()
 # Re-audit the preserved NPU tensors; pack-V keeps actual resident raw inputs.
 sys.argv=[sys.argv[0],'--context',str(tmp/(name+'-compact.pt')),'--output',str(b/name/'compact-audit.json')];audit.main()
out=tmp/'native-pair-cu-v1-v10-evidence.tar.gz';assert not out.exists()
folders=sorted([p for p in b.iterdir() if p.is_dir() and (p.name.startswith('native-pair') or p.name in models or p.name.startswith('native-v6-taskonly') or p.name in ('native-resident-h8-vpack-v9','native-resident-h8-vpack-chunk21-v9','native-resident-vpack-paired-h8-short-v9','native-unified-v10','native-unified-h8-dense-chunk21-v10','native-unified-h8-cu-odd-v10'))])
with tarfile.open(out,'w:gz') as tar:
 for p in folders:tar.add(p,arcname=p.name)
 for p in tmp.iterdir():
  if p.is_dir() and any(p.name.startswith(x) for x in ('profile-native-pair','profile-native-resident-vpack-paired','profile-native-v6-taskonly')):tar.add(p,arcname=p.name)
 for name in models:tar.add(tmp/(name+'-compact.pt'),arcname=name+'-compact.pt')
 for name in ('native-pair-h8-chunk1-v1','native-unified-h8-cu-odd-v10'):tar.add(tmp/(name+'.pt'),arcname=name+'.pt')
 for p in b.glob('artifacts/*.log'):
  if any(x in p.name for x in ('native-pair','native-v6-taskonly','native-resident-h8-vpack','native-resident-vpack-paired','native-unified-h8-cu-odd','native-unified-h8-varlen-short','native-unified-h8-dense-chunk21')):tar.add(p,arcname='logs/'+p.name)
 for name in ('audit_native_context.py','build_native_resident.py','profile_state_map.py','validate_state_map.py','selected_contract.py','summarize_msprof.py'):tar.add(s/'scripts/kda_c32_autonomous'/name,arcname='scripts/'+name)
 tar.add(s/'tests/c32_profile_guard.py',arcname='scripts/c32_profile_guard.py')
 for name in ('run_pair_round.py','run_pair_vpack_round.py','run_cu_round.py','run_taskonly_round.py','msprof-help-task-only.txt','archive_pair_cu.py'):tar.add(tmp/name,arcname='orchestration/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
