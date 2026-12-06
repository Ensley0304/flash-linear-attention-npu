#!/usr/bin/env python3
"""Export all measured samples and separate setup/wall/memory from saved evidence."""
import argparse,csv,hashlib,json,math,tarfile
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','manifest','stage','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    manifest=json.loads(a.manifest.read_text());assert hashlib.sha256(a.archive.read_bytes()).hexdigest()==manifest['sha256']
    stage=json.loads(a.stage.read_text());expected={r['path']:r['sha256'] for r in manifest['members']}
    samples=[];setup=[]
    with tarfile.open(a.archive,'r:gz') as t:
        def read(name):
            data=t.extractfile(name).read();assert hashlib.sha256(data).hexdigest()==expected[name]
            return json.loads(data)
        for summary,case_root in stage['sources']:
            data=read(summary)
            for c in data.get('cases',data.get('completed')):
                r=read(case_root+'/'+c['case']+'/accuracy/result.json')
                workspace=[v['workspace_bytes'] for v in r['public_poison_canary']];assert not workspace or len(set(workspace))==1
                setup.append(dict(case=c['case'],CPU_FP64_reference_seconds=r['CPU_reference_seconds'],
                    first_public_call_wall_us=c['cold_wall_us'][0],second_public_call_wall_us=c['cold_wall_us'][1],
                    SDK_workspace_bytes=workspace[0] if workspace else None,workspace_control='strided C64' if c['config'].get('canary_strided') else 'ordinary DUT',
                    resident_before_DUT_bytes=c['public_memory']['resident_before_bytes'],
                    peak_allocated_before_C64_bytes=c['public_memory']['peak_allocated_bytes'],
                    peak_reserved_before_C64_bytes=c['public_memory']['peak_reserved_bytes']))
                indexes=c.get('global_raw_row_indexes',c.get('global_raw_indexes'))
                for g in c['groups']:
                    for i,(kernel,wall) in enumerate(zip(g['kernel_samples_us'],g['wall_us'])):
                        call=next(v for v in c['calls'] if v['label']==f"group-{g['index']}-sample-{i}")
                        assert math.isclose(kernel,sum(call['task_us']),abs_tol=1e-8)
                        left,right=call['raw_start'],call['raw_end']
                        if indexes:left,right=indexes[left],indexes[right-1]+1
                        samples.append(dict(case=c['case'],group=g['index'],requested_chunk=g['requested_chunk'],sample=i,
                            kernel_us=kernel,synchronized_wall_us=wall,raw_row_start=left,raw_row_end_exclusive=right,
                            raw_task_us=json.dumps(call['task_us'])))
    assert len(setup)==100 and len(samples)==1680
    for filename,rows in [('measured-samples.csv',samples),('setup-and-workspace.csv',setup)]:
        with (a.output/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    print('AUX_TABLES',len(samples),'measured complete calls',len(setup),'setup/workspace records')

if __name__=='__main__':main()
