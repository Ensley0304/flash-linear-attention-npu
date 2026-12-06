from pathlib import Path
import datetime,json,os,re,subprocess,sys,time
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
observations=[];availability=b/'artifacts/native-cu-parallel-any-idle-v1.json'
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
# Complete independent work starts only after the current own NPU runner exits.
previous=Path('/proc/351654/cmdline');begin=time.monotonic()
while previous.exists():
 cmd=previous.read_bytes().replace(bytes([0]),b' ').decode(errors='replace')
 if '/tmp/run_global_wu_v6.py' not in cmd:break
 if time.monotonic()-begin>3600:raise RuntimeError('bounded dependency wait; no context opened')
 time.sleep(5)
case='h4-t16384-varlen';build='native-cu-parallel-h4-batch-v1';ref='native-cu-h4-batch-control-v1'
name='native-cu-h4-batch-control-odd-cu-v1'
run(name,'validate_state_map.py',ref,'native-unified-v10',case,['--wait-idle-seconds','600','--diagnostic-tokens','224','--diagnostic-cu','0,32,96,224','--repeat','1','--dump-context',str(tmp/(name+'.pt'))])
subprocess.run([sys.executable,str(s/'scripts/kda_c32_autonomous/audit_native_context.py'),'--context',str(tmp/(name+'.pt')),'--output',str(b/name/'audit.json')],cwd=s,check=True)
for label,tokens,cu in [('odd-cu',224,'0,32,96,224'),('wrap-cu',672,'0,64,256,672'),('short',None,None)]:
 name='native-cu-parallel-h4-'+label+'-v1'
 extra=['--wait-idle-seconds','600','--expect-reference-uint8','--dump-context',str(tmp/(name+'.pt'))]
 if tokens:extra+=['--diagnostic-tokens',str(tokens),'--diagnostic-cu',cu,'--repeat','1']
 run(name,'validate_state_map.py',build,ref,case,extra)
 audit=[sys.executable,str(s/'scripts/kda_c32_autonomous/audit_native_context.py'),'--context',str(tmp/(name+'.pt')),'--output',str(b/name/'audit.json')]
 if tokens is None:audit+=['--compact-output',str(tmp/(name+'-compact.pt'))]
 subprocess.run(audit,cwd=s,check=True)
name='native-cu-parallel-h4-paired-short-v1'
run(name,'profile_state_map.py',build,ref,case,['--profile-dir',str(tmp/('profile-'+name))],False)
task=b/name/'task-summary.json'
if task.exists() and json.loads(task.read_text())['C64_over_C32']>=1.5:
 name='native-cu-parallel-h4-paired-short-reverse-v1'
 run(name,'profile_state_map.py',build,ref,case,['--reverse-bracket','--profile-dir',str(tmp/('profile-'+name))],False)
