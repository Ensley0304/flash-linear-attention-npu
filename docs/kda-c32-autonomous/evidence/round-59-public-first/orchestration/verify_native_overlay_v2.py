from pathlib import Path
import json,hashlib
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');source=b/'native-cann-opp-v2/vendors/fla_npu_transformer';dest=b/'native-public-python-v2/fla_npu/opp/vendors/fla_npu_overlay_kda_native_v2';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();diff=[];equal=[]
for p in source.rglob('*'):
 if not p.is_file():continue
 k=p.relative_to(source);q=dest/k
 if not q.is_file() or sha(p)!=sha(q):diff.append(k.as_posix())
 else:equal.append(k.as_posix())
assert diff==['bin/set_env.bash'];checked=[]
for c in json.loads((b/'native-public-parent-build-v2/build-proof.json').read_text())['configs']:
 ms=[p for p in dest.rglob('*.o') if sha(p)==c['object_sha256']];assert len(ms)==1,(c['config'],len(ms));checked.append(dict(config=c['config'],installed_object=str(ms[0]),sha256=c['object_sha256']))
old=json.loads((b/'artifacts/native-private-install-v2.json').read_text());assert all(sha(Path(p))==v for p,v in old['shared_critical_sha256'].items())
r=dict(scope='original overlay manager completed in isolated package; no NPU yet',all_seven_installed_object_bytes_equal_build=True,objects=checked,shared_critical_unchanged=True,payload_regular_files_equal=len(equal),only_changed_file='bin/set_env.bash',change_reason='original install_opp regenerates package-local ordered activation script',private_python=str(b/'native-public-venv-v2/bin/python'))
(b/'artifacts/native-private-overlay-v2.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
