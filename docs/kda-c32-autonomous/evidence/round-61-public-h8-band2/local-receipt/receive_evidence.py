from pathlib import Path
import subprocess,hashlib,json,tarfile,gzip,time,os,shutil
out=Path(__file__).resolve().parent;partial=out/'round61-public-h8-b2-evidence.tar.gz.partial';target=out/'round61-public-h8-b2-evidence.tar.gz'
assert not partial.exists() and not target.exists();assert shutil.disk_usage(out).free>=12*1024**3
ssh=['ssh','-i','C:/Users/w00929470/.ssh/id_ed25519_codex','-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','ConnectTimeout=10','root@199.211.3.2']
command=ssh+['/data/codex-kda-c32-autonomous-a3-20261205/venv/bin/python /data/codex-kda-c32-autonomous-a3-20261205/artifacts/round61-stream-evidence.py']
start=time.monotonic()
with partial.open('xb') as output,(out/'stream-ssh-stderr.log').open('xb') as error:
 proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=output,stderr=error,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
 print('STREAM_STARTED owned_ssh_PID',proc.pid,flush=True)
 last=0
 while proc.poll() is None:
  elapsed=time.monotonic()-start
  if elapsed-last>=30:
   print('STREAM_PROGRESS bytes',partial.stat().st_size,'elapsed_seconds',round(elapsed),flush=True);last=elapsed
  if elapsed>3600:
   proc.terminate();proc.wait();raise TimeoutError('own archive SSH exceeded one hour; partial retained')
  time.sleep(1)
 assert proc.returncode==0,('archive SSH failed; partial and stderr retained',proc.returncode)
print('STREAM_TRANSFERRED bytes',partial.stat().st_size,'; verifying every member',flush=True)
seen=set();manifest=None
with gzip.open(partial,'rb') as z:
 with tarfile.open(fileobj=z,mode='r|') as t:
  for member in t:
   assert member.isfile() and not member.name.startswith('/') and '..' not in Path(member.name).parts
   stream=t.extractfile(member)
   if member.name=='file-manifest.json':
    assert manifest is None;manifest=json.loads(stream.read());continue
   assert manifest is not None and member.name in manifest['files'];h=hashlib.sha256()
   for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
   expected=manifest['files'][member.name]
   assert member.size==expected['bytes'] and h.hexdigest()==expected['sha256'],member.name
   assert member.name not in seen;seen.add(member.name)
 while z.read(1<<20):pass
assert seen==set(manifest['files'])
h=hashlib.sha256()
with partial.open('rb') as f:
 for block in iter(lambda:f.read(1<<20),b''):h.update(block)
partial.rename(target)
report=dict(archive=str(target),bytes=target.stat().st_size,sha256=h.hexdigest(),members_readback_sha_verified=len(seen),gzip_end_verified=True,
 input_contexts_embedded=False,input_dependencies=manifest['input_archive'],remote_full_archive_created=False,wall_seconds=time.monotonic()-start)
(out/'local-archive-readback.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8',newline='\n')
(out/'file-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8',newline='\n')
print(json.dumps(report),flush=True)
