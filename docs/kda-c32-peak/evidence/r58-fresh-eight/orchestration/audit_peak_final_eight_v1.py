from pathlib import Path
import json,csv,statistics,hashlib
b=Path('/data/codex-kda-c32-peak-a3-20261206');root=b/'peak-final-eight-v1';retry=b/'peak-final-eight-last-timing-retry-v1';old=Path('/data/codex-kda-c32-autonomous-a3-20261205');selection=json.loads((b/'peak-candidates-v1/peak-build-index.json').read_text());out=b/'artifacts/round58-final-audit-v1.json';assert not out.exists()
config={case:c for c in selection['configs'] for case in c['cases']};rows=[];rawtasks=0;c64calls=0;headcount=windowcount=0
for case,c in config.items():
 r=root/case;cpu=json.loads((r/'cpu/original-CPU.json').read_text());capture=json.loads((r/'capture/result.json').read_text());assert cpu['passed'] and cpu['all_eight_input_storages_equal_accepted_baseline'] and cpu['roundtrip_storage_verified']
 assert capture['loaded']['sha256']==c['object_sha256'] and capture['finite'] and capture['poison_equal'] and capture['precision_pass'] is None
 assert not json.loads((r/'capture-guard.json').read_text())['foreign']
 reports=[];perf=retry if case=='h8-t131072-varlen' else r
 for suffix in ('task','task-reverse'):
  actual=json.loads((perf/suffix/'result.json').read_text());guard=json.loads((perf/suffix/'measurement-guard.json').read_text());stats=json.loads((perf/suffix/'task-summary.json').read_text());assert guard['no_foreign_observed_in_padded_windows'];assert actual['loaded']['sha256']==c['object_sha256']
  original=json.loads((old/('final-direct-v1-'+case+'-task')/'result.json').read_text());assert actual['c64_runtime_identity']==original['c64_runtime_identity']
  csvs=list((perf/('profile-'+suffix)).rglob('op_summary_*.csv'));assert len(csvs)==1
  with csvs[0].open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
  rawtasks+=len(raw);candidate=[x for x in raw if x['Op Name']==actual['loaded']['entry']];stages=('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize');c64=[x for x in raw if any(x['Op Name'].endswith('_'+s+'_'+s) for s in stages)]
  assert len(c64)==21 and all(x['Op Name'].endswith('_'+stages[i%3]+'_'+stages[i%3]) for i,x in enumerate(c64));c64calls+=len(c64)//3
  sums=[sum(float(c64[i*3+j]['Task Duration(us)']) for j in range(3)) for i in range(2,7)]
  assert sums==stats['C64_complete']['samples_us'] and statistics.median(sums)==stats['C64_complete']['median_us']
  samples=[float(x['Task Duration(us)']) for x in (candidate[4:9] if suffix=='task-reverse' else candidate[-5:])];assert samples==stats['C32']['samples_us']
  assert {(x['Block Num'],x['Mix Block Num']) for x in candidate}=={('20','40')}
  reports.append(dict(path=str(perf/suffix),csv=str(csvs[0]),csv_sha256=hashlib.sha256(csvs[0].read_bytes()).hexdigest(),task_statistics=stats,guard_pass=True,c64_identity_equal_round53=True))
 ratios=[reports[0]['task_statistics']['C64_over_C32'],reports[1]['task_statistics']['C64_over_C32'],reports[1]['task_statistics']['C64_over_C32_after']]
 headcount+=len(cpu['heads']);windowcount+=len(cpu['boundary_windows'])
 row=dict(case=case,config=c['id'],object_sha256=c['object_sha256'],baseline_object_sha256=c['baseline_object_sha256'],changed=c['changed'],original_attention_pass=True,heads_pass=len(cpu['heads']),boundary_windows_pass=len(cpu['boundary_windows']),nonfinite_output=cpu['output_nonfinite'],nonfinite_state=cpu['state_nonfinite'],auxiliary_FP32_state_strict_pass=cpu['auxiliary_FP32_state_strict']['result'],input_sha256=cpu['input_sha256'],actual_tensor_sha256=cpu['tensor_storage_sha256'],original_FP64_report=str(r/'cpu/original-CPU.json'),context=str(r/'context.pt'),actual_and_original_golden=str(r/'cpu/actual-and-original-golden.pt'),ratios=ratios,all_at_least_1p8=min(ratios)>=1.8,workspace_bytes=capture['workspace_bytes'],reports=reports)
 if c['changed']:
  fwd,rev=[x['task_statistics'] for x in reports];row['baseline_over_candidate']=[fwd['before_over_candidate'],fwd['after_over_candidate'],rev['middle_over_candidate_before'],rev['middle_over_candidate_after']];assert min(row['baseline_over_candidate'])>1.02
 else:row['baseline_relation']='exact unchanged object; fresh bracket is G5'
 rows.append(row)
assert len(rows)==8 and headcount==48 and windowcount==384 and all(x['all_at_least_1p8'] for x in rows)
negative=json.loads((root/'h4-t16384-dense/cpu/original-CPU.json').read_text())['negative_controls'];assert len(negative)==2 and all(not x['result']['result'] for x in negative)
reject=json.loads((root/'h8-t131072-varlen/task/measurement-guard.json').read_text());assert not reject['no_foreign_observed_in_padded_windows']
report=dict(scope='developer self-verified complete private direct selection; not formal ACLNN/Stable/ATK acceptance',baseline_commit=selection['baseline_commit'],rows=rows,whole_passes=8,head_passes=headcount,boundary_window_passes=windowcount,actual_input_storages_equal_baseline=64,all_original_attention_pass=True,all_at_least_1p8=True,auxiliary_FP32_state_strict_failures=sum(not x['auxiliary_FP32_state_strict_pass'] for x in rows),accepted_profile_batches=16,accepted_raw_tasks=rawtasks,C64_ordered_complete_calls=c64calls,rejected_attempt=str(root/'h8-t131072-varlen/task'),negative_controls_rejected=True,goal_complete=False)
out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2));print('ROWS',json.dumps([dict(case=x['case'],c32=x['reports'][0]['task_statistics']['C32']['median_us'],c64=x['reports'][0]['task_statistics']['C64_complete']['median_us'],min_ratio=min(x['ratios']),max_ratio=max(x['ratios']),relative=x.get('baseline_over_candidate'),workspace=x['workspace_bytes']) for x in rows]))
