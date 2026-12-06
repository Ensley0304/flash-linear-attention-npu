from pathlib import Path
import datetime,json,os,re,statistics,subprocess,sys,time
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
name='native-cu-av-roles-h8-diagnostic-v2';out=b/name;prof=tmp/('profile-'+name)
assert not out.exists() and not prof.exists()
original=json.loads((b/'native-cu-av-roles-h8-v1/map-build.json').read_text())
control=json.loads((b/'native-cu-av-roles-h8-trace-off-control-v2/map-build.json').read_text())
assert original['objects'][0]['sha256']==control['objects'][0]['sha256']
start=time.monotonic();observations=[]
while True:
 text=subprocess.check_output(['npu-smi','info'],text=True)
 assert {int(x) for x in re.findall(r'^\|\s+(\d+)\s+Ascend910\s',text,re.M)}==set(range(8))
 occupied={2*int(c)+int(k) for c,k,p in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',text,re.M)}
 observations.append(dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),occupied_selectors=sorted(occupied)))
 selector=next((x for x in [0,2,4,6,8,10,12,14,1,3,5,7,9,11,13,15] if x not in occupied),None)
 if selector is not None:break
 if time.monotonic()-start>=600:raise RuntimeError('bounded idle wait, no context')
 time.sleep(5)
os.environ['ASCEND_RT_VISIBLE_DEVICES']=str(selector)
out.mkdir();(out/'availability.json').write_text(json.dumps(observations,indent=2)+'\n')
sys.path.insert(0,str(s/'tests'));from c32_profile_guard import collect,interference
cmd=[sys.executable,str(s/'scripts/kda_c32_autonomous/validate_state_map.py'),'--build',str(b/'native-cu-av-roles-h8-trace-v2'),'--baseline-build',str(b/'baseline-build'),'--reference-map-build',str(b/'native-cu-av-roles-h8-v1'),'--expect-reference-uint8','--case','h8-t16384-varlen','--card',str(selector//2),'--chip',str(selector%2),'--host-poison','--wait-idle-seconds','600','--clean-idle-seconds','15','--repeat','1','--output',str(out)]
print('START diagnostic',name,'selector',selector,flush=True)
audit=collect(cmd,prof,selector//2,selector%2,profiler_options=['--task-time=l0','--ai-core=off'])
r=json.loads((out/'result.json').read_text());foreign=interference(audit,r['correctness_windows'])
(out/'diagnostic-guard.json').write_text(json.dumps(dict(scope='both actual poison/diagnostic launches, original two-second padded guard; no performance acceptance',windows=r['correctness_windows'],foreign_in_padded_windows=foreign,no_foreign_observed_in_padded_windows=not bool(foreign)),indent=2)+'\n')
assert r['trace_enabled'] and r['precision_pass'] and r['reference_output_uint8_equal'] and r['reference_state_uint8_equal']
assert not foreign,'diagnostic counters under foreign occupancy; do not classify'
rows=r['native_diagnostic_cycles'];assert len(rows)==60;summary={}
for role,count in [('score',4),('state',16),('s0',32),('corr',8)]:
 chosen=[x for x in rows if x['role']==role];assert len(chosen)==count and all(x['total']>0 for x in chosen)
 fields=dict(score=['factor_wait'],state=['factor_wait','gamma_wait','solve_wait','corr_wait'],s0=['free_wait','score_wait','prepare_elapsed','solve_elapsed'],corr=['busy'])[role]
 summary[role]=dict(median_total=statistics.median(x['total'] for x in chosen),min_total=min(x['total'] for x in chosen),max_total=max(x['total'] for x in chosen),local_fraction={k:statistics.median(x[k]/x['total'] for x in chosen) for k in fields})
summary['inference_scope']='All sixty roles are local elapsed only; preparation/solve intervals include their actual retired DMA; do not sum waits into hard bounds or subtract cross-core clocks'
(out/'diagnostic-summary.json').write_text(json.dumps(dict(scope='instrumented local elapsed only, no speed or cross-core clock differences',accepted_diagnostic=True,summary=summary),indent=2)+'\n')
print(json.dumps(summary),flush=True)
