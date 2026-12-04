"""Offline verification of archived P12 device evidence and exact sources."""
import argparse,csv,hashlib,json,statistics,tarfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('evidence',type=Path);p.add_argument('--source-root',type=Path);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=a.evidence
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
digests={name:sha(root/'pool-v2'/(name+'.o')) for name in ('pool8','pool12')}
for name,digest in digests.items():assert digest==sha(root/'pool-rebuild-final'/(name+'.o'))
sources=[]
source_archive=root/'pool-source-v3.tar'
with tarfile.open(source_archive) as archive:
    for member in archive.getmembers():
        if not member.isfile():continue
        digest=hashlib.sha256(archive.extractfile(member).read()).hexdigest()
        if a.source_root:assert digest==sha(a.source_root/member.name),member.name
        sources.append(dict(path=member.name,sha256=digest))
for path in (root/'pool-short-v2').glob('*.json'):
    result=json.loads(path.read_text());assert result['pool_output_state_bytewise']
    for name,digest in digests.items():assert result['loaded_objects'][name]['sha256']==digest
rows=json.loads((root/'selected-eight-v3/summary.json').read_text());assert len(rows)==8
raw=[]
for path in (root/'selected-eight-v3/all-cases').rglob('op_summary_*.csv'):raw+=list(csv.DictReader(path.open()))
captures=[i for i,x in enumerate(raw) if x['Op Name']=='chunk_kda_c32_replay_capture'];assert len(captures)==8
for row,capture in zip(rows,captures):
    assert row['valid'] and row['precision']['mixed_output']['result']
    assert row['precision']['output']['nonfinite']==row['precision']['state']['nonfinite']==0
    result=json.loads((root/'selected-eight-v3'/(row['case']+'.json')).read_text())
    assert result['physical_device_selector']=='11' and result['device_name']=='Ascend910_9362'
    assert not result['timing_output_final_state']
    if row['strategy']=='pool12':
        assert result['pool_prepared_suffix_bytewise'] and result['pool_suffix_chunks']==4
        entry='chunk_kda_c32_pool12';assert row['object_sha256']==digests['pool12']
    elif row['strategy']=='old':entry='chunk_kda_c32_replay_full'
    else:entry='chunk_kda_c32_replay_full_bridge_'+row['strategy']
    end=[i for i in range(capture,len(raw)) if raw[i]['Op Name'].endswith('_ChunkKdaFwdFinalize_ChunkKdaFwdFinalize')][6]
    tail=raw[end-27:end+1];assert [x['Op Name'] for x in tail[:7]]==[entry]*7
    samples=[float(x['Task Duration(us)']) for x in tail[2:7]]
    assert samples==row['selected']['samples_us'] and statistics.median(samples)==row['selected']['median_us']
    baseline=[];names=[]
    for k in range(3):
        tasks=tail[7+k::3];assert len(tasks)==7
        names.append(tasks[0]['Op Name']);assert all(x['Op Name']==names[-1] for x in tasks)
        baseline.append([float(x['Task Duration(us)']) for x in tasks[2:7]])
    assert ['Prepare' in names[0],'ChunkFwdH' in names[1],'Finalize' in names[2]]==[True]*3
    sums=[sum(x) for x in zip(*baseline)];assert sums==row['c64_full']['samples_us']
    assert row['c64_over_selected']==statistics.median(sums)/statistics.median(samples)
for batch in ('pool-full-v2','pool-confirm-v2'):
    for row in json.loads((root/batch/'summary.json').read_text()):
        assert row['valid'] and not row['external_or_unknown_pids']
        assert row['mapping']['p8']==row['mapping']['p12']==[['11','20','40']]
        for name,digest in digests.items():assert row['loaded_objects'][name]['sha256']==digest
assert all(x['own'] for x in json.loads((root/'selected-eight-v3/processes.json').read_text()))
poison=list((root/'pool-poison-v2').glob('*.json'));assert len(poison)==10
for path in poison:
    result=json.loads(path.read_text())
    assert result['pool_poison_check'] and result['pool_output_state_bytewise'] and result['pool_prepared_suffix_bytewise']
    for name,digest in digests.items():assert result['loaded_objects'][name]['sha256']==digest
c64=json.loads((root/'c64-manifest-check.json').read_text());assert c64['unchanged'] and c64['files_checked']==120
report=dict(source_archive_sha256=sha(source_archive),measured_driver_source_sha256=sha(root/'pool-source-final.tar'),source_files=sources,object_sha256=digests,
    selected_rows=rows,untraced_same_chip_valid=True,forward_reverse_valid=True,c64_manifest=c64,
    poison_cases_valid=len(poison),
    mixed_output_gate_all8=True,auxiliary_final_state_gate='not passed, original V2 also fails; model disables export',
    goal_1p8_achieved=all(x['c64_over_selected']>=1.8 for x in rows))
a.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8',newline='\n')
print('verified sources',len(sources),'eight complete call rows and two reverse confirmation rows')
