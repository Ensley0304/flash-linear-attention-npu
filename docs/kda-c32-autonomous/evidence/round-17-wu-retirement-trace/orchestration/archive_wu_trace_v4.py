from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
names=['native-wu-gamma-h4-mbeta-trace-short-v4','native-wu-gamma-h4-mbeta-trace-short-v4-r2','native-wu-gamma-h4-mbeta-trace-short-v4-r3']
for i,name in enumerate(names):
 r=json.loads((b/name/'result.json').read_text());g=json.loads((b/name/'diagnostic-guard.json').read_text())
 assert r['trace_enabled'] and r['precision_pass'] and r['reference_output_uint8_equal'] and r['reference_state_uint8_equal']
 assert g['no_foreign_observed_in_padded_windows']==(i==2)
out=tmp/'native-wu-trace-v4-guarded-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for name in names:
  tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name)
 for name in ['native-wu-gamma-h4-mbeta-trace-v4','native-wu-gamma-h4-mbeta-v4-default-control']:tar.add(b/name,arcname=name)
 for name in ['run_wu_mbeta_trace_v4.py','run_wu_mbeta_trace_v4_r2.py','run_wu_mbeta_trace_v4_r3.py','archive_wu_trace_v4.py']:tar.add(tmp/name,arcname='orchestration/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size)),flush=True)
