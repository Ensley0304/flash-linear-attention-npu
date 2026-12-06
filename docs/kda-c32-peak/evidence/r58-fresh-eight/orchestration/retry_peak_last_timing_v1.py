from pathlib import Path
import json,os,re,subprocess,sys,time
b=Path('/data/codex-kda-c32-peak-a3-20261206');s=b/'source';root=b/'peak-final-eight-v1';out=b/'peak-final-eight-last-timing-retry-v1';assert not out.exists();out.mkdir()
index=json.loads((b/'peak-candidates-v1/peak-build-index.json').read_text());c=next(x for x in index['configs'] if 'h8-t131072-varlen' in x['cases']);assert not c['changed']
cpu=json.loads((root/'h8-t131072-varlen/cpu/original-CPU.json').read_text());assert cpu['passed'] and cpu['all_eight_input_storages_equal_accepted_baseline']
old=root/'h8-t131072-varlen/task/measurement-guard.json';reject=json.loads(old.read_text());assert not reject['no_foreign_observed_in_padded_windows']
(out/'rejected-attempt.json').write_text(json.dumps(dict(path=str(old),guard=reject,policy='retain original rejection; no relabel or relaxed padding'),indent=2)+'\n')
for suffix,extra in [('task',[]),('task-reverse',['--reverse-bracket'])]:
 start=time.monotonic()
 while True:
  text=subprocess.check_output(['npu-smi','info'],text=True);busy={2*int(c)+int(k) for c,k,p in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',text,re.M)}
  selector=next((x for x in [2,4,6,8,10,12,14,1,3,5,7,9,11,15] if x not in busy),None)
  if selector is not None:break
  if time.monotonic()-start>600:raise RuntimeError('no idle chip')
  time.sleep(5)
 args=[sys.executable,str(s/'scripts/kda_c32_autonomous/profile_peak_state_map.py'),'--build',str(Path(c['receipt']).parent),'--baseline-build','/data/codex-kda-c32-autonomous-a3-20261205/baseline-build','--case','h8-t131072-varlen','--card',str(selector//2),'--chip',str(selector%2),'--host-poison','--output',str(out/suffix),'--profile-dir',str(out/('profile-'+suffix)),*extra]
 (out/(suffix+'-command.json')).write_text(json.dumps(dict(command=args,selector=selector),indent=2)+'\n')
 print('START',suffix,'selector',selector,flush=True)
 with (out/(suffix+'.log')).open('w') as f:subprocess.run(args,cwd=s,env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=str(selector)),stdout=f,stderr=subprocess.STDOUT,check=True)
 assert json.loads((out/suffix/'measurement-guard.json').read_text())['no_foreign_observed_in_padded_windows'];print('END',suffix,flush=True)
print('LAST_TIMING_RETRY_COMPLETE',flush=True)
