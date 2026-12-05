from pathlib import Path
import hashlib,json
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');tmp=Path('/tmp/codex-kda-c32-autonomous-a3-20261205')
accuracy=json.loads((b/'artifacts/native-unified-eight-precision-v10.json').read_text());rows=[]
for item in accuracy['rows']:
 row=dict(item,performance_status='pending');name='native-unified-taskonly-'+item['case']+'-v10'
 for candidate in [name,*sorted(p.name for p in b.glob(name+'-r*') if p.is_dir())]:
  out=b/candidate;prof=tmp/('profile-'+candidate)
  if not out.exists():continue
  if not (out/'measurement-guard.json').exists():row.update(performance_status='running_or_failed',performance_path=str(out));continue
  guard=json.loads((out/'measurement-guard.json').read_text())
  if not guard['no_foreign_observed_in_padded_windows']:
   row.update(performance_status='rejected_foreign',performance_path=str(out));continue
  if not(out/'task-summary.json').exists():row.update(performance_status='missing_summary',performance_path=str(out));continue
  config=json.loads((prof/'collection-config.json').read_text());assert config['profiler_options']==['--task-time=l0','--ai-core=off']
  assert hashlib.sha256((prof/'guard.py').read_bytes()).hexdigest()==config['guard_sha256']
  result=json.loads((out/'result.json').read_text());assert result['loaded']['sha256']==item['object_sha256']
  summary=json.loads((out/'task-summary.json').read_text());assert len(summary['C32']['samples_us'])==len(summary['C64_complete']['samples_us'])==5
  row.update(performance_status='valid_forward_only',performance_path=str(out),c32_us=summary['C32']['median_us'],c64_complete_us=summary['C64_complete']['median_us'],measured_forward_ratio=summary['C64_over_C32'],forward_ge_1_8=summary['C64_over_C32']>=1.8)
  break
 rows.append(row)
report=dict(scope='eight original precision; independent task-only forward performance; no final routing/ATK/goal completion claim',goal_complete=False,all_precision_pass=all(r['precision_pass'] for r in rows),rows=rows)
(b/'artifacts/native-unified-eight-status-v10.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps([dict(case=r['case'],status=r['performance_status'],ratio=r.get('measured_forward_ratio'),c32_us=r.get('c32_us'),c64_us=r.get('c64_complete_us')) for r in rows],indent=2))
