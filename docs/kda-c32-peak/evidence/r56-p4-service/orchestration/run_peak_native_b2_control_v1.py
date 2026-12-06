from pathlib import Path
import datetime,json,os,re,subprocess,sys,time
b=Path('/data/codex-kda-c32-peak-a3-20261206');s=b/'source';old=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=b/'contexts';tmp.mkdir(exist_ok=True)
observations=[];availability=b/'artifacts/native-b2-p4-control-idle-v1.json';assert not availability.exists()
def choose():
 start=time.monotonic()
 while True:
  out=subprocess.check_output(['npu-smi','info'],text=True)
  assert {int(x) for x in re.findall(r'^\|\s+(\d+)\s+Ascend910\s',out,re.M)}==set(range(8))
  occupied={2*int(c)+int(k) for c,k,p in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',out,re.M)}
  observations.append(dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),occupied=sorted(occupied)))
  availability.write_text(json.dumps(dict(scope='read-only availability, no reservation; excludes0 after old B4 fault and13 after independent review',observations=observations),indent=2)+'\n')
  selector=next((x for x in [2,4,6,8,10,12,14,1,3,5,7,9,11,15] if x not in occupied),None)
  if selector is not None:return selector
  if time.monotonic()-start>600:raise RuntimeError('no idle chip; no context opened')
  time.sleep(5)
def run(name,script,extra):
 assert not (b/name).exists();selector=choose();log=b/'artifacts'/(name+'.log');assert not log.exists();env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=str(selector))
 args=[sys.executable,str(s/'scripts/kda_c32_autonomous'/script),'--build',str(b/'native-b2-p4-control-v1'),'--baseline-build',str(old/'baseline-build'),'--reference-map-build',str(b/'native-b1-cd71-anchor-v1'),'--case','h8-t16384-dense','--card',str(selector//2),'--chip',str(selector%2),'--host-poison','--output',str(b/name),*extra]
 print('START',name,'selector',selector,flush=True)
 with log.open('w') as f:r=subprocess.run(args,cwd=s,env=env,stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 if r.returncode:raise RuntimeError(str(log))
for label,tokens in [('chunk1',32),('wrap',672),('short',None)]:
 name='native-b2-p4-control-'+label+'-v1';extra=['--wait-idle-seconds','600','--dump-context',str(tmp/(name+'.pt'))]
 if tokens:extra+=['--diagnostic-tokens',str(tokens),'--repeat','1']
 run(name,'validate_state_map.py',extra)
 r=json.loads((b/name/'result.json').read_text());assert r['precision_pass']
 print('PRECISION',label,'strict_output',r.get('reference_output_uint8_equal'),'strict_state',r.get('reference_state_uint8_equal'),flush=True)
 subprocess.run([sys.executable,str(s/'scripts/kda_c32_autonomous/audit_native_context.py'),'--context',str(tmp/(name+'.pt')),'--output',str(b/name/'audit.json')],cwd=s,check=True)
for suffix,extra in [('task',[]),('task-reverse',['--reverse-bracket'])]:
 name='native-b2-p4-control-'+suffix+'-v1';run(name,'profile_state_map.py',[*extra,'--profile-dir',str(b/('profile-'+name))])
print('CONTROL_COMPLETE: full original Native B2/P4C16; this is NOT the proposed40S0 CubeCorr architecture',flush=True)
