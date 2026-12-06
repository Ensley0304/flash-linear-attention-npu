from pathlib import Path
import json,sys,subprocess,os,re,time
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';r=json.loads((b/'artifacts/native-wheel-installed-v4.json').read_text());out=b/'native-public-first-h4-v4b';assert not out.exists();out.mkdir()
start=time.monotonic()
while True:
 text=subprocess.check_output(['npu-smi','info'],text=True);busy={2*int(c)+int(k) for c,k,pid in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',text,re.M)}
 selector=next((x for x in (2,4,6,8,10,12,14,1,3,5,7,9,11,15) if x not in busy),None)
 if selector is not None:break
 if time.monotonic()-start>600:raise RuntimeError('no idle chip')
 time.sleep(5)
os.environ['ASCEND_RT_VISIBLE_DEVICES']=str(selector);os.environ['KDA_A3_C32_NATIVE']='1';sys.path.insert(0,str(s/'tests'));from c32_profile_guard import collect,interference
context=Path('/data/codex-kda-c32-peak-a3-20261206/peak-final-eight-v1/h4-t16384-dense/context.pt')
command=['bash','/tmp/native_public_python_v4.sh',str(s/'scripts/kda_c32_autonomous/validate_public_native.py'),'--context',str(context),'--output',str(out/'accuracy'),'--expected-package',r['package'],'--expect-direct-uint8']
(out/'launch.json').write_text(json.dumps(dict(command=command,selector=selector),indent=2)+'\n');print('START normal public model H4 short, selector',selector,flush=True)
audit=collect(command,out/'profile',selector//2,selector%2,profiler_options=['--task-time=l0','--ai-core=off']);result=json.loads((out/'accuracy/result.json').read_text());foreign=interference(audit,result['correctness_windows']);(out/'guard.json').write_text(json.dumps(dict(foreign=foreign,no_foreign_in_original_padded_windows=not foreign),indent=2)+'\n');assert not foreign and result['precision_pass'] and result['direct_uint8_equal']
print('PUBLIC_FIRST_COMPLETE original CPU and uint8 control passed; inspect actual task/type/key',flush=True)
