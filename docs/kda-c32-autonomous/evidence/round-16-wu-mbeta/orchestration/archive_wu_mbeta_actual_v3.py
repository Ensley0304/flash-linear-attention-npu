from pathlib import Path
import hashlib,json,sys,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
name='native-wu-gamma-h4-mbeta-short-v3';r=json.loads((b/name/'result.json').read_text())
assert r['precision_pass'] and r['model_case'] and r['wu_m_beta'] and r['finite'] and r['poison_equal']
sys.path.insert(0,str(s/'scripts/kda_c32_autonomous'));import audit_native_context as audit
sys.argv=[str(s/'scripts/kda_c32_autonomous/audit_native_context.py'),'--context',str(tmp/(name+'-compact.pt')),'--output',str(b/name/'compact-audit.json')];audit.main()
guard=json.loads((b/'native-wu-gamma-h4-mbeta-paired-short-v3/measurement-guard.json').read_text());assert guard['no_foreign_observed_in_padded_windows']
out=tmp/'native-wu-mbeta-actual-v3-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for p in b.iterdir():
  if p.is_dir() and p.name.startswith('native-wu-gamma-h4-mbeta-') and p.name.endswith('v3'):tar.add(p,arcname=p.name)
 tar.add(tmp/'profile-native-wu-gamma-h4-mbeta-paired-short-v3',arcname='profile-native-wu-gamma-h4-mbeta-paired-short-v3')
 for label in ['chunk1','short']:
  labelname='native-wu-gamma-h4-mbeta-'+label+'-v3';postfix='-compact' if label=='short' else ''
  tar.add(tmp/(labelname+postfix+'.pt'),arcname=labelname+postfix+'.pt')
 for p in b.glob('artifacts/*'):
  if p.suffix in ['.json','.log'] and (p.name.startswith('wu-mbeta-gamma-') or p.name=='native-wu-any-idle-v3-mbeta.json' or p.name.startswith('native-wu-gamma-h4-mbeta-') and p.name.endswith('v3.log')):tar.add(p,arcname='artifacts/'+p.name)
 for name in ['audit_native_context.py','build_native_resident.py','validate_state_map.py','analyze_wu.py']:tar.add(s/'scripts/kda_c32_autonomous'/name,arcname='scripts/'+name)
 for name in ['run_native_wu_mbeta_v3.py','archive_wu_mbeta_actual_v3.py']:tar.add(tmp/name,arcname='orchestration/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
