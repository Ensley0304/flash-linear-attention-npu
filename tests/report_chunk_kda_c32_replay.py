"""Join verified CSV summaries and corrected precision records; no NPU work."""
import hashlib
import json
from pathlib import Path
import sys

root=Path(sys.argv[1])
for name in ('recovery-evidence','supplement-evidence','completion-evidence','scope-validation-evidence'):
    archive=root/(name+'.tar')
    expected=(root/(name+'.tar.sha256')).read_text().split()[0]
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected,name
profile_root=Path(sys.argv[2]) if len(sys.argv)>2 else root/'named-v3/profiles-matched-scope'
if profile_root.name=='profiles-matched-scope':
    archive=root/'matched-scope-evidence.tar'
    expected=(root/'matched-scope-evidence.tar.sha256').read_text().split()[0]
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
rows=json.loads((profile_root/'corrected-task-summary.json').read_text())
assert len(rows)==8
for row in rows:
    label=row['case']
    data=json.loads((root/'named-v3/profiles-chip15'/(label+'.json')).read_text())
    measured=json.loads((profile_root/(label+'.json')).read_text())
    if profile_root.name=='profiles-matched-scope':
        assert measured['correctness_output_final_state'] is True
        assert measured['timing_output_final_state'] is False
    row['timing_output_final_state']=measured.get('timing_output_final_state','legacy C32=true/C64=false')
    row['measurement_profile']=profile_root.name
    if label in ('h4-t16384-dense','h4-t131072-dense'):
        suffix='t16' if label=='h4-t16384-dense' else 't128'
        data=json.loads((root/'named-v3'/('corrected-quartet-'+suffix+'.json')).read_text())
    row['precision']={k:data[k] for k in ('bytewise_output','bytewise_state',
        'fp64_output','fp64_state','precision_status')}
    scope_name='scope-'+str(data['heads'])+'-'+str(data['tokens'])+'-'+('varlen' if 'varlen' in label else 'dense')+'.json'
    scope=json.loads((root/'named-v3'/scope_name).read_text())
    assert scope['bytewise_timed_output'] and scope['timing_output_final_state'] is False
    row['bytewise_attention_only_scope']=True
    assert data['bytewise_output'] and data['bytewise_state']
    assert all(data[k]['nonfinite']==0 for k in ('fp64_output','fp64_state'))
    row['precision_record']='corrected quartet host reconstruction' if label in (
        'h4-t16384-dense','h4-t131072-dense') else 'original paired session'
    row['additional_core_speedup_needed_for_1_8']=1.8/row['c64_over_h']
    print(label,*(round(row['measurements'][k]['median'],3) for k in (
        'full','ho','h','prepare','c64_full','ChunkFwdH')),
        round(row['c64_over_full'],4),round(row['c64_over_h'],4))
(root/'final-eight-results.json').write_text(json.dumps(rows,indent=2))
