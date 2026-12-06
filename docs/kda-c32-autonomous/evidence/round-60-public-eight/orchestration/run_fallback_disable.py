from pathlib import Path
import sys,os,json,re,subprocess,time,csv
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';out=b/'native-public-fallback-disable-v1'
assert not out.exists();out.mkdir()
sys.path.insert(0,str(s/'tests'));from c32_profile_guard import collect,interference
begin=time.monotonic()
while True:
 text=subprocess.check_output(['npu-smi','info'],text=True)
 busy={2*int(c)+int(k) for c,k,pid in re.findall(r'^\|\s+(\d+)\s+([01])\s+\|\s+(\d+)\s+\|',text,re.M)}
 selector=next((x for x in (2,4,6,8,10,12,14,1,3,5,7,9,11,15) if x not in busy),None)
 if selector is not None:break
 if time.monotonic()-begin>600:raise RuntimeError('no idle chip; no NPU context opened')
 time.sleep(5)
os.environ['ASCEND_RT_VISIBLE_DEVICES']=str(selector);os.environ['KDA_A3_C32_NATIVE']='0'
command=['bash',str(b/'native-public-eight-v1/public-python.sh'),str(s/'scripts/kda_c32_autonomous/validate_public_native.py'),
 '--context','/data/codex-kda-c32-autonomous-coordinator-review-20261206/h4-t16384-dense/context.pt',
 '--output',str(out/'accuracy'),'--expected-package',str(b/'native-public-venv-v4/lib/python3.12/site-packages/fla_npu'),'--reference-inputs']
(out/'launch.json').write_text(json.dumps(dict(command=command,selector=selector,native_env='0'),indent=2)+'\n')
print('FALLBACK_START selector',selector,flush=True)
audit=collect(command,out/'profile',selector//2,selector%2,profiler_options=['--task-time=l0','--ai-core=off'])
r=json.loads((out/'accuracy/result.json').read_text());foreign=interference(audit,r['correctness_windows'])
(out/'guard.json').write_text(json.dumps(dict(foreign=foreign,no_foreign_in_original_padded_windows=not foreign),indent=2)+'\n')
paths=list((out/'profile').rglob('op_summary_*.csv'));assert len(paths)==1
with paths[0].open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
proof=dict(case=r['case'],native_env=r['native_env'],precision_pass=r['precision_pass'],head_passes=len(r['heads']),boundary_passes=len(r['boundary_windows']),
 direct_uint8_equal=r['direct_uint8_equal'],task_rows=rows,guard_pass=not foreign,
 scope='only disable-native fallback, original H4 short model; other changed-attribute fallbacks not verified')
(out/'route-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
assert not foreign and r['precision_pass'] and r['native_env']=='0'
assert len(rows)==2 and all('ChunkKdaFwdFused' in row['Op Name'] and 'TryKdaChunkForwardNative' not in row['Op Name'] for row in rows)
print(json.dumps({k:proof[k] for k in ('case','precision_pass','head_passes','boundary_passes','direct_uint8_equal','guard_pass')}),flush=True)
