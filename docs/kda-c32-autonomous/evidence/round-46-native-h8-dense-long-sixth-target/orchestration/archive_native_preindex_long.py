from pathlib import Path
import hashlib,json,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205');prefix='native-gate-preindex-long-h8'
names=[prefix+'-'+x+'-v1' for x in ['wrap-long-config','long']];perf=[prefix+'-'+x+'-v1' for x in ['paired-long','paired-long-reverse']]
proof=dict(scope='preindex sixth candidate repeated >=1.8 with better margin; final fresh eight must recheck, no final routing/ATK acceptance',goal_complete=False,measurements={})
for name in names:
 r=json.loads((b/name/'result.json').read_text());assert r['precision_pass'] and r['reference_output_uint8_equal'] and r['reference_state_uint8_equal'];assert json.loads((b/name/'audit.json').read_text())['passed']
for name in perf:
 assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
 t=json.loads((b/name/'task-summary.json').read_text());assert t['C64_over_C32']>=1.8 and t.get('C64_over_C32_after',1.8)>=1.8;proof['measurements'][name]=t
p=b/'artifacts/native-h8-dense-preindex-sixth-target-v1.json';assert not p.exists();p.write_text(json.dumps(proof,indent=2)+'\n');print('PASS original precision and original padded guard, sixth target >=1.8 in both brackets; positive strict reference and better margin',flush=True)
out=tmp/'native-h8-dense-preindex-long-sixth-target-v1-evidence.tar.gz';assert not out.exists()
with tarfile.open(out,'w:gz') as tar:
 for name in names:
  tar.add(b/name,arcname=name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log');ctx=name+('-compact.pt' if name.endswith('-long-v1') else '.pt');tar.add(tmp/ctx,arcname='contexts/'+ctx)
 for name in perf:
  tar.add(b/name,arcname=name);tar.add(tmp/('profile-'+name),arcname='profile-'+name);tar.add(b/'artifacts'/(name+'.log'),arcname='artifacts/'+name+'.log')
 for name in ['native-gate-preindex-h8-v1','native-preindex-off-control-h8-v1','native-single-free-repeat-ginput-h8-v1']:tar.add(b/name,arcname=name)
 tar.add(p,arcname='artifacts/'+p.name);tar.add(b/'artifacts/native-gate-preindex-long-h8-any-idle-v1.json',arcname='artifacts/native-gate-preindex-long-h8-any-idle-v1.json')
 for name in ['run_native_preindex_long_v1.py','archive_native_preindex_long.py']:tar.add(Path('/tmp')/name,arcname='orchestration/'+name)
print(json.dumps(dict(archive=str(out),sha256=hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),bytes=out.stat().st_size,repeated_candidate_targets=6,goal_complete=False)),flush=True)
