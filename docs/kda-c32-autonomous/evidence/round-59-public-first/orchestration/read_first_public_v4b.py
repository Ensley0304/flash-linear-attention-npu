from pathlib import Path
import json,csv
b=Path('/data/codex-kda-c32-autonomous-a3-20261205');out=b/'native-public-first-h4-v4b';p=next((out/'profile').rglob('op_summary_*.csv'))
with p.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
report=json.loads((out/'accuracy/result.json').read_text());selected=[{k:r.get(k) for k in ('Op Name','Op Type','Task Type','Block Num','Mix Block Num','Task Duration(us)')} for r in rows]
assert len(rows)==2 and all('KdaC32H4DenseShort' in r['Op Name'] for r in rows);assert all((r['Block Num'],r['Mix Block Num'])==('20','40') for r in rows)
package=b/'native-public-venv-v4/lib/python3.12/site-packages/fla_npu';assert report['package']==str(package/'__init__.py');assert all(str(package) in x for x in report['mapped_libraries'] if x.endswith('libcust_opapi.so') or x.endswith('libfla_npu_stable.so'))
r=dict(scope='first actual standard public route, no timed warm2/repeat5 acceptance yet',case=report['case'],task_rows=selected,original_CPU_FP64_mixed=report['precision_pass'],uint8_equal_frozen_direct=report['direct_uint8_equal'],actual_package=report['package'],actual_opapi=report['opapi_libraries'],original_PID_guard=json.loads((out/'guard.json').read_text()))
(out/'route-proof.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
