from pathlib import Path
import hashlib,json,subprocess,sys,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205');s=b/'source'
stem5='native-wu-gamma-h4-prune';stem6='native-wu-gamma-h4-cube-y'
name=stem5+'-short-v5'
subprocess.run([sys.executable,str(s/'scripts/kda_c32_autonomous/audit_native_context.py'),'--context',str(tmp/(name+'.pt')),'--output',str(b/name/'audit.json'),'--compact-output',str(tmp/(name+'-compact.pt'))],check=True)
helpers=[tmp/'run_native_wu_prune_v5.py',tmp/'run_native_wu_cube_y_v6.py',Path('/tmp/archive_wu_v5_v6.py')]
assert all(p.is_file() for p in helpers)
out=tmp/'native-wu-prune-cube-y-v5-v6-evidence-r2.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for stem,version,labels in [(stem5,'v5',['chunk21','short']),(stem6,'v6',['chunk1','chunk21','short'])]:
  for label in labels:
   n=f'{stem}-{label}-{version}';r=json.loads((b/n/'result.json').read_text());assert r['precision_pass']
   if version=='v6':assert json.loads((b/n/'audit.json').read_text())['passed']
   tar.add(b/n,arcname=n)
   if label=='short':tar.add(tmp/(n+'-compact.pt'),arcname='contexts/'+n+'-compact.pt')
   else:tar.add(tmp/(n+'.pt'),arcname='contexts/'+n+'.pt')
   tar.add(b/'artifacts'/(n+'.log'),arcname='artifacts/'+n+'.log')
  n=f'{stem}-paired-short-{version}'
  assert json.loads((b/n/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
  tar.add(b/n,arcname=n);tar.add(tmp/('profile-'+n),arcname='profile-'+n)
  tar.add(b/'artifacts'/(n+'.log'),arcname='artifacts/'+n+'.log')
 for n in ['native-wu-gamma-h4-prune-v5','native-wu-gamma-h4-cube-y-v6']:tar.add(b/n,arcname=n)
 for p in sorted((b/'artifacts').glob('wu-mbeta-cube-y-*-v1.json')):tar.add(p,arcname='cpu/'+p.name)
 for p in helpers:tar.add(p,arcname='orchestration/'+p.name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
