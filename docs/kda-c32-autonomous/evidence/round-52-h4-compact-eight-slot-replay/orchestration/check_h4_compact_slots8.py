from pathlib import Path
import hashlib,json,subprocess,sys,tarfile
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205');tool=b/'source/scripts/kda_c32_autonomous/audit_native_context.py'
out=b/'native-h4-cube-compact-slots8-roundtrip-v2';assert not out.exists();out.mkdir()
for label,ref in [('short','native-slots8-h4-b2-ginput-short-v1'),('long','native-h4-cube-corr-b2-control-long-v1')]:
 name='native-h4-cube-corr-b2-'+label+'-v1';compact=tmp/(name+'-compact-v2.pt')
 args=[sys.executable,str(tool),'--context',str(tmp/(name+'.pt')),'--reference-context',str(tmp/(ref+'-compact.pt')),'--compact-output',str(compact),'--output',str(out/(label+'-from-raw.json'))]
 subprocess.run(args,check=True)
 subprocess.run([sys.executable,str(tool),'--context',str(compact),'--output',str(out/(label+'-from-compact.json'))],check=True)
 r=json.loads((out/(label+'-from-raw.json')).read_text());c=json.loads((out/(label+'-from-compact.json')).read_text())
 assert r['passed'] and c['passed'] and r['rows']==c['rows']
(out/'README.txt').write_text('CPU-only re-audit of retained actual NPU raw slots. Primary old audit used the correct eight-slot base; old compact helper copied Kplus with local%4. This fixes only compact replay, retains all historical raw reports, and proves both raw and compact actual beta operand checks identical. No NPU launch or new speed claim.\n')
with tarfile.open(tmp/'native-h4-compact-slots8-roundtrip-v2-evidence.tar.gz','w:gz') as tar:
 tar.add(out,arcname=out.name);tar.add(tool,arcname='tools/audit_native_context.py');tar.add(Path(__file__),arcname='orchestration/check_h4_compact_slots8.py')
 for label in ['short','long']:tar.add(tmp/('native-h4-cube-corr-b2-'+label+'-v1-compact-v2.pt'),arcname='contexts/'+label+'-compact-v2.pt')
arc=tmp/'native-h4-compact-slots8-roundtrip-v2-evidence.tar.gz';print(json.dumps(dict(sha256=hashlib.file_digest(arc.open('rb'),'sha256').hexdigest(),bytes=arc.stat().st_size)),flush=True)
