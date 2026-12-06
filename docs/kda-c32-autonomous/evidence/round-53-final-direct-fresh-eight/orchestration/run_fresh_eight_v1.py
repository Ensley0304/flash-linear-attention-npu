from pathlib import Path
import datetime,json,os,re,subprocess,sys,time
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
observations=[];availability=b/'artifacts/final-direct-eight-any-idle-v1.json'
assert not availability.exists()
def choose():
 start=time.monotonic();print('Waiting for an idle A3 chip; bounded 600 seconds.',flush=True)
 while True:
  out=subprocess.check_output(['npu-smi','info'],text=True)
  assert {int(x) for x in re.findall(r'^\|\s+(\d+)\s+Ascend910\s',out,re.M)}==set(range(8))
  occupied={2*int(c)+int(k) for c,k,p in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',out,re.M)}
  observations.append(dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),occupied_selectors=sorted(occupied)))
  availability.write_text(json.dumps(dict(scope='read-only availability; selector0 skipped after own B4 first-case hardware fault; no reset or reservation',observations=observations),indent=2)+'\n')
  free=next((x for x in [2,4,6,8,10,12,14,1,3,5,7,9,11,13,15] if x not in occupied),None)
  if free is not None:return free
  if time.monotonic()-start>=600:raise RuntimeError('all A3 chips occupied; no context opened')
  time.sleep(5)
def run(name,script,build,ref,case,extra,required=True):
 log=b/'artifacts'/(name+'.log');assert not log.exists()
 selector=choose();env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=str(selector));print('START',name,'selector',selector,flush=True)
 args=[sys.executable,str(s/'scripts/kda_c32_autonomous'/script),'--build',str(b/build),'--baseline-build',str(b/'baseline-build'),'--case',case,'--card',str(selector//2),'--chip',str(selector%2),'--host-poison','--output',str(b/name),*extra]
 with log.open('w') as f:r=subprocess.run(args,cwd=s,env=env,stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 if required and r.returncode:raise RuntimeError(str(log))
index=json.loads((b/'final-candidates-v1/final-build-index.json').read_text())
assert len(index['configs'])==7 and all(x['byte_equal_measured_object'] for x in index['configs'])
completed=[]
for config in index['configs']:
 for case in config['cases']:
  build='final-candidates-v1/'+config['id'];prefix='final-direct-v1-'+case
  run(prefix+'-precision','validate_state_map.py',build,None,case,['--wait-idle-seconds','600'])
  result=json.loads((b/(prefix+'-precision')/'result.json').read_text());assert result['precision_pass']
  for suffix,extra in [('-task',[]),('-task-reverse',['--reverse-bracket'])]:
   name=prefix+suffix
   run(name,'profile_state_map.py',build,None,case,[*extra,'--profile-dir',str(tmp/('profile-'+name))])
   assert json.loads((b/name/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows']
   t=json.loads((b/name/'task-summary.json').read_text())
   if t['C64_over_C32']<1.8 or t.get('C64_over_C32_after',1.8)<1.8:
    raise RuntimeError('fresh candidate target below1.8: '+name)
  completed.append(case)
  print('FRESH_DIRECT_PASS',case,flush=True)
  (b/'artifacts/final-direct-eight-progress-v1.json').write_text(json.dumps(dict(completed=completed,scope='fresh direct candidate acceptance; public adaptation and ATK pending',goal_complete=False),indent=2)+'\n')
