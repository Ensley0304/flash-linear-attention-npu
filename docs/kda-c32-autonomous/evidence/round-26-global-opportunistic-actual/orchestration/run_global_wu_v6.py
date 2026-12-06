from pathlib import Path
import datetime,json,os,re,subprocess,sys,time
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
observations=[];availability=b/'artifacts/global-wu-opportunistic-any-idle-v6.json'
assert not availability.exists()
def choose():
 start=time.monotonic();print('Waiting for an idle A3 chip; bounded 600 seconds.',flush=True)
 while True:
  out=subprocess.check_output(['npu-smi','info'],text=True)
  assert {int(x) for x in re.findall(r'^\|\s+(\d+)\s+Ascend910\s',out,re.M)}==set(range(8))
  occupied={2*int(c)+int(k) for c,k,p in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',out,re.M)}
  observations.append(dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),occupied_selectors=sorted(occupied)))
  availability.write_text(json.dumps(dict(scope='read-only availability, not a reservation or measurement guard',observations=observations),indent=2)+'\n')
  free=next((x for x in [0,2,4,6,8,10,12,14,1,3,5,7,9,11,13,15] if x not in occupied),None)
  if free is not None:return free
  if time.monotonic()-start>=600:raise RuntimeError('all A3 chips occupied; no context opened')
  time.sleep(5)
def run(name,script,build,ref,case,extra,required=True):
 log=b/'artifacts'/(name+'.log');assert not log.exists()
 selector=choose();env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=str(selector));print('START',name,'selector',selector,flush=True)
 args=[sys.executable,str(s/'scripts/kda_c32_autonomous'/script),'--build',str(b/build),'--baseline-build',str(b/'baseline-build'),'--reference-map-build',str(b/ref),'--case',case,'--card',str(selector//2),'--chip',str(selector%2),'--host-poison','--output',str(b/name),*extra]
 with log.open('w') as f:r=subprocess.run(args,cwd=s,env=env,stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 if required and r.returncode:raise RuntimeError(str(log))
# Only wait for the exact earlier own runner; no second NPU context.
previous=Path('/proc/314253/cmdline');begin=time.monotonic()
while previous.exists():
 cmd=previous.read_bytes().replace(bytes([0]),b' ').decode(errors='replace')
 if '/tmp/run_global_wu_v5.py' not in cmd:break
 if time.monotonic()-begin>3600:raise RuntimeError('bounded dependency wait; no context opened')
 time.sleep(5)
assert json.loads((b/'global-wu-h8-b1-distance2-short-v5/result.json').read_text())['precision_pass']
assert json.loads((b/'global-wu-h4-b2-distance1-short-v5/result.json').read_text())['precision_pass']
for stem,build,ref,case,strict in [
 ('h8-b2-opportunistic','global-wu-h8-b2-opportunistic-v6','global-wu-h8-b2-distance6-v4','h8-t16384-dense',True),
 ('h8-b1-opportunistic','global-wu-h8-b1-opportunistic-v6','global-wu-h8-b1-distance2-v5','h8-t16384-dense',True),
 ('h4-b2-opportunistic','global-wu-h4-b2-opportunistic-v6','global-wu-h4-b2-distance1-v5','h4-t16384-dense',True)]:
 for label,tokens in [('chunk1',32),('chunk21',672),('short',None)]:
  name='global-wu-'+stem+'-'+label+'-v6'
  extra=['--wait-idle-seconds','600','--dump-context',str(tmp/(name+'.pt'))]
  if strict:extra+=['--expect-reference-uint8']
  if tokens:extra+=['--diagnostic-tokens',str(tokens),'--repeat','1']
  run(name,'validate_state_map.py',build,ref,case,extra)
  audit=[sys.executable,str(s/'scripts/kda_c32_autonomous/audit_native_context.py'),'--context',str(tmp/(name+'.pt')),'--output',str(b/name/'audit.json')]
  if tokens is None:audit+=['--compact-output',str(tmp/(name+'-compact.pt'))]
  subprocess.run(audit,cwd=s,check=True)
 name='global-wu-'+stem+'-paired-short-v6'
 run(name,'profile_state_map.py',build,ref,case,['--profile-dir',str(tmp/('profile-'+name))],False)
