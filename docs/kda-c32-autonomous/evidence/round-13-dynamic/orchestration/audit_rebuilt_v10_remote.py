from pathlib import Path
import hashlib,json
b=Path('/data/codex-kda-c32-autonomous-a3-20261205')
old=json.loads((b/'native-unified-v10/map-build.json').read_text());new=json.loads((b/'native-unified-v10-rebuild-current/map-build.json').read_text())
rows=[]
for obj in old['objects']:
 candidate=next(x for x in new['objects'] if x['key']==obj['key'])
 actual=hashlib.sha256((b/'native-unified-v10-rebuild-current'/candidate['file']).read_bytes()).hexdigest()
 assert actual==candidate['sha256']==obj['sha256']
 assert candidate['entry']==obj['entry']
 rows.append(dict(key=obj['key'],entry=obj['entry'],sha256=actual,byte_identical=True))
assert len(rows)==7
out=b/'artifacts/native-v10-current-rebuild-audit.json'
out.write_text(json.dumps(dict(scope='all seven freshly rebuilt current-source objects exactly match V10 used for eight original precision and guarded forward timings',rows=rows),indent=2)+'\n')
print('ALL_SEVEN_V10_OBJECTS_BYTE_IDENTICAL')
