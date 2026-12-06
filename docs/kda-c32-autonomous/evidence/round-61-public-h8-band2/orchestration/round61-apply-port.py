from pathlib import Path
import tarfile,hashlib,json,shutil
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';out=b/'native-public-port-h8-v5';assert not out.exists();out.mkdir()
with tarfile.open(b/'artifacts/round61-port-inputs.tar.gz','r:gz') as t:
 m=json.loads(t.extractfile('port-manifest.json').read());payload={rel:t.extractfile('source/'+rel).read() for rel in m}
 for rel,row in m.items():
  target=(s/rel).resolve();assert target.is_relative_to(s.resolve()) and not Path(rel).is_absolute() and '..' not in Path(rel).parts
  assert hashlib.sha256(payload[rel]).hexdigest()==row['sha256']
  if row['expected_prior_sha256'] is not None:assert target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest()==row['expected_prior_sha256'],rel
  elif target.exists():assert target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest()==row['sha256'],rel
 for rel,row in m.items():
  target=s/rel
  if target.exists():
   saved=out/'previous-sources'/rel;saved.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(target,saved)
  target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload[rel])
(out/'port-manifest.json').write_text(json.dumps(m,indent=2)+'\n')
print('six source files preflighted, prior files preserved, applied',flush=True)
