from pathlib import Path
import datetime,json,os,re,subprocess,sys,time
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
observations=[];availability=b/'artifacts/native-wu-any-idle-v6-cube-y.json'
assert not availability.exists()
def choose():
 start=time.monotonic();print('Waiting for any idle A3 chip; bounded600 seconds, no context.',flush=True)
 while True:
  out=subprocess.check_output(['npu-smi','info'],text=True)
  cards={int(x) for x in re.findall(r'^\|\s+(\d+)\s+Ascend910\s',out,re.M)};assert cards==set(range(8))
  occupied={2*int(c)+int(k) for c,k,p in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',out,re.M)}
  observations.append(dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),occupied_selectors=sorted(occupied)))
  availability.write_text(json.dumps(dict(scope='read-only availability, not a reservation or measurement guard',observations=observations),indent=2)+'\n')
  free=next((x for x in [0,2,4,6,8,10,12,14,1,3,5,7,9,11,13,15] if x not in occupied),None)
  if free is not None:return free
  if time.monotonic()-start>=600:raise RuntimeError('all A3 chips occupied; no NPU context opened by this runner')
  time.sleep(5)
def run(name,script,extra,required=True):
 log=b/'artifacts'/(name+'.log');assert not log.exists()
 selector=choose();env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=str(selector));print('START',name,'selector',selector,flush=True)
 args=[sys.executable,str(s/'scripts/kda_c32_autonomous'/script),'--build',str(b/'native-wu-gamma-h4-cube-y-v6'),'--baseline-build',str(b/'baseline-build'),'--reference-map-build',str(b/'native-wu-gamma-h4-prune-v5'),'--case','h4-t16384-dense','--card',str(selector//2),'--chip',str(selector%2),'--host-poison','--output',str(b/name),*extra]
 with log.open('w') as f:r=subprocess.run(args,cwd=s,env=env,stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 if required and r.returncode:raise RuntimeError(str(log))
for label,tokens in [('chunk1',32),('chunk21',672),('short',None)]:
 name='native-wu-gamma-h4-cube-y-'+label+'-v6';extra=['--wait-idle-seconds','600','--dump-context',str(tmp/(name+'.pt'))]
 if tokens:extra+=['--diagnostic-tokens',str(tokens),'--repeat','1']
 run(name,'validate_state_map.py',extra)
 audit=[sys.executable,str(s/'scripts/kda_c32_autonomous/audit_native_context.py'),'--context',str(tmp/(name+'.pt')),'--output',str(b/name/'audit.json')]
 if tokens is None:audit+=['--compact-output',str(tmp/(name+'-compact.pt'))]
 print('AUDIT',name,flush=True);subprocess.run(audit,cwd=s,check=True)
name='native-wu-gamma-h4-cube-y-paired-short-v6'
run(name,'profile_state_map.py',['--profile-dir',str(tmp/('profile-'+name))],False)
