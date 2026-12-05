from pathlib import Path
import json,os,subprocess,sys,hashlib
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');s=b/'source';tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='14'
cases=json.loads((s/'docs/kda-c32-autonomous/cases.json').read_text())['cases']
receipt=json.loads((b/'native-unified-v10/map-build.json').read_text());rows=[]
for case in cases:
 name='native-unified-h8-varlen-short-v10' if case['id']=='h8-t16384-varlen' else 'native-unified-'+case['id']+'-v10'
 p=b/name/'result.json';r=json.loads(p.read_text());item=next(x for x in receipt['objects'] if x['key']==case['key'])
 assert r['precision_pass'] and r['model_case'] and r['finite'] and r['poison_equal']
 assert r['tokens']==case['tokens'] and r['loaded']['sha256']==item['sha256']
 assert r['validator_sha256']==hashlib.sha256((p.parent/'validator.py').read_bytes()).hexdigest()
 expected=[0,case['tokens']//8,3*case['tokens']//8,case['tokens']] if case['varlen'] else None
 assert r['runtime_config']['cu_seqlens']==expected
 rows.append(dict(case=case['id'],result=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),precision_pass=True,fp64_nrmse=r['fp64_nrmse'],object_sha256=item['sha256'],auxiliary_state_pass=r['state_mixed_auxiliary']['result']))
(b/'artifacts/native-unified-eight-precision-v10.json').write_text(json.dumps(dict(scope='all eight fresh original CPU FP64/mixed attention, not final ATK or speed acceptance',rows=rows),indent=2)+'\n')
print('EIGHT_PRECISION_PASS',flush=True)
for case in cases:
 name='native-unified-taskonly-'+case['id']+'-v10';log=b/'artifacts'/(name+'.log');assert not log.exists()
 cmd=[sys.executable,str(s/'scripts/kda_c32_autonomous/profile_state_map.py'),'--build',str(b/'native-unified-v10'),'--baseline-build',str(b/'baseline-build'),'--case',case['id'],'--card','7','--chip','0','--host-poison','--output',str(b/name),'--profile-dir',str(tmp/('profile-'+name))]
 print('START',name,flush=True)
 with log.open('w') as f:r=subprocess.run(cmd,cwd=s,stdout=f,stderr=subprocess.STDOUT)
 print('END',name,r.returncode,flush=True)
 # Preserve any failed/interfered collection and continue independent rows.
