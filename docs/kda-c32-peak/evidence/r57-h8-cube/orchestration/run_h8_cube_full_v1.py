from pathlib import Path
import datetime,json,os,re,subprocess,sys,time
b=Path('/data/codex-kda-c32-peak-a3-20261206');s=b/'source';old=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=b/'contexts';tmp.mkdir(exist_ok=True)
observations=[];availability=b/'artifacts/h8-cube-b2-full-idle-v1.json';assert not availability.exists()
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
def run(name,build,extra):
 assert not (b/name).exists();selector=choose();log=b/'artifacts'/(name+'.log');assert not log.exists();env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=str(selector))
 args=[sys.executable,str(s/'scripts/kda_c32_autonomous/validate_peak_state_map.py'),'--build',str(b/build),'--baseline-build',str(old/'baseline-build'),'--reference-map-build',str(b/'native-b1-cd71-anchor-v1'),'--case','h8-t16384-dense','--card',str(selector//2),'--chip',str(selector%2),'--host-poison','--wait-idle-seconds','600','--output',str(b/name),*extra]
 print('START',name,'selector',selector,flush=True)
 with log.open('w') as f:r=subprocess.run(args,cwd=s,env=env,stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 if r.returncode:raise RuntimeError(str(log))
 result=json.loads((b/name/'result.json').read_text());assert result['precision_pass'] and result['finite'] and result['poison_equal']
 print('PRECISION',name,'mixed',result['output_mixed']['result'],'anchor_bits',result.get('reference_output_uint8_equal'),'state_bits',result.get('reference_state_uint8_equal'),flush=True)
for label,tokens in [('chunk1',32),('wrap',672),('short',None)]:
 names={family:'h8-'+family+'-'+label+'-v1' for family in ('slots8-reference','cube-b2-full')}
 contexts={family:tmp/(name+'.pt') for family,name in names.items()}
 for family,build in [('slots8-reference','h8-slots8-factor-reference-v1'),('cube-b2-full','h8-cube-b2-full-v1')]:
  extra=['--dump-context',str(contexts[family])]
  if tokens:extra+=['--diagnostic-tokens',str(tokens),'--repeat','1']
  if family=='slots8-reference':extra+=['--expect-reference-uint8']
  run(names[family],build,extra)
 subprocess.run([sys.executable,str(s/'scripts/kda_c32_autonomous/audit_native_context.py'),'--context',str(contexts['cube-b2-full']),'--reference-context',str(contexts['slots8-reference']),'--output',str(b/names['cube-b2-full']/'audit.json'),'--compact-output',str(tmp/(names['cube-b2-full']+'-compact.pt'))],cwd=s,check=True)
print('FULL_PRECISION_COMPLETE: independent H8 dense P4/C16/S0x40 complete online forward; not a speed acceptance',flush=True)
