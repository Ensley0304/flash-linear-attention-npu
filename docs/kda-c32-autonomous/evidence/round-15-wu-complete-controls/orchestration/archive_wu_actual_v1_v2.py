from pathlib import Path
import hashlib,io,json,sys,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
sys.path.insert(0,str(s/'scripts/kda_c32_autonomous'));import audit_native_context as audit
models=['native-wu-gamma-h4-short-v1-r2','native-wu-gamma-h4-early-short-v2']
for name in models:
 r=json.loads((b/name/'result.json').read_text());assert r['precision_pass'] and r['model_case'] and r['finite'] and r['poison_equal']
 if 'early' in name:assert r['reference_output_uint8_equal'] and r['reference_state_uint8_equal']
 sys.argv=[str(s/'scripts/kda_c32_autonomous/audit_native_context.py'),'--context',str(tmp/(name+'-compact.pt')),'--output',str(b/name/'compact-audit-bundle.json')];audit.main()
for name in ['native-wu-gamma-h4-paired-short-v1-r2','native-wu-gamma-h4-early-paired-short-v2']:
 assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
 q=json.loads((b/name/'task-summary.json').read_text());assert len(q['C32']['samples_us'])==len(q['C64_complete']['samples_us'])==5
control=json.loads((b/'native-wu-gamma-h4-early-v3-default-control/map-build.json').read_text())['objects'][0]
old=json.loads((b/'native-wu-gamma-h4-early-v2/map-build.json').read_text())['objects'][0]
assert control['sha256']==old['sha256']
(b/'artifacts/native-wu-mbeta-default-control.json').write_text(json.dumps(dict(scope='new M-beta disabled gives exactly the V2 tested early binary',sha256=control['sha256'],default_off_byte_identical=True),indent=2)+'\n')
out=tmp/'native-wu-actual-v1-v2-mbeta-cpu-v3-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for p in b.iterdir():
  if p.is_dir() and (p.name.startswith('native-wu-gamma-h4-') and (p.name.endswith('v1-r2') or p.name.endswith('v2')) or p.is_dir() and p.name in ['native-wu-gamma-h4-early-v3-default-control','native-wu-gamma-h4-mbeta-v3']):tar.add(p,arcname=p.name)
 for name in ['native-wu-gamma-h4-paired-short-v1-r2','native-wu-gamma-h4-early-paired-short-v2']:tar.add(tmp/('profile-'+name),arcname='profile-'+name)
 for name in models:tar.add(tmp/(name+'-compact.pt'),arcname=name+'-compact.pt')
 tar.add(tmp/'native-wu-gamma-h4-chunk1-v1-r2.pt',arcname='native-wu-gamma-h4-chunk1-v1-r2.pt')
 for p in b.glob('artifacts/*'):
  if p.suffix in ['.json','.log'] and (p.name.startswith('wu-mbeta-gamma-') or p.name in ['native-wu-any-idle-r2.json','native-wu-any-idle-v2-early.json','native-wu-mbeta-default-control.json'] or p.name.startswith('native-wu-gamma-h4-') and (p.name.endswith('v1-r2.log') or p.name.endswith('v2.log'))):tar.add(p,arcname='artifacts/'+p.name)
 for name in ['audit_native_context.py','build_native_resident.py','validate_state_map.py','analyze_wu.py']:tar.add(s/'scripts/kda_c32_autonomous'/name,arcname='scripts/'+name)
 for name in ['run_native_wu_any_idle_r2.py','run_native_wu_early_v2.py','archive_wu_actual_v1_v2.py']:tar.add(tmp/name,arcname='orchestration/'+name)
 # The first real V1 audit predates M-beta support. Preserve that exact tool.
 with tarfile.open(tmp/'native-wu-gamma-preflight-v1-index-evidence.tar.gz') as oldtar:
  raw=oldtar.extractfile('scripts/audit_native_context.py').read();info=tarfile.TarInfo('frozen-v14-tools/audit_native_context.py');info.size=len(raw);tar.addfile(info,io.BytesIO(raw))
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
