from pathlib import Path
import zipfile,hashlib,json
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');out=b/'native-public-package-v5/wheel-delta-proof.json';assert not out.exists()
old=next((b/'native-wheel-dist-v4').glob('*.whl'));new=next((b/'native-wheel-dist-v5').glob('*.whl'))
with zipfile.ZipFile(old) as a,zipfile.ZipFile(new) as z:
 old_names={n for n in a.namelist() if n.endswith('.o')};new_names={n for n in z.namelist() if n.endswith('.o')};assert old_names==new_names
 rows=[]
 for name in sorted(old_names):
  before=hashlib.sha256(a.read(name)).hexdigest();after=hashlib.sha256(z.read(name)).hexdigest();rows.append(dict(member=name,old_sha256=before,new_sha256=after,changed=before!=after))
 changed=[r for r in rows if r['changed']];assert len(changed)==1 and '/kda_c32_h8_dense/' in changed[0]['member']
 c64=[r for r in rows if any('/'+op+'/' in r['member'] for op in ('chunk_kda_fwd_prepare','chunk_fwd_h','chunk_kda_fwd_finalize'))]
 assert c64 and all(not r['changed'] for r in c64)
 report=dict(scope='actual ZIP binary storage delta, all kernels not only seven native entries',old_wheel_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),new_wheel_sha256=hashlib.sha256(new.read_bytes()).hexdigest(),
 total_objects=len(rows),changed_objects=changed,unchanged_objects=len(rows)-1,C64_family_objects=c64,all_other_objects_byte_equal=True,objects=rows)
out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(total_objects=len(rows),changed_objects=len(changed),C64_objects=len(c64),all_other_objects_byte_equal=True)),flush=True)
