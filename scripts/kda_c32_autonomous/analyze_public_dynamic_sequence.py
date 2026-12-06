#!/usr/bin/env python3
"""Audit every task of a serial, synchronized multi-T native/C64 capture.

No timestamp widening and no task filtering. Native calls have exactly one
MIX; complete C64 calls have the ordered P/H/F triple. All call boundaries are
host synchronization boundaries. Device/host timestamp differences are retained.
"""
import argparse,csv,json
from pathlib import Path
from selected_contract import ROOT
from public_dynamic_analysis import analyze

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def process(batch,matrix,package,out):
    assert not out.exists();out.mkdir(parents=True)
    for name in ('analyze_public_dynamic_sequence.py','public_dynamic_analysis.py'):
        (out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    launch=json.loads((batch/'launch.json').read_text());selector=launch['selector']
    audit=json.loads((batch/'profile/processes.json').read_text())
    import sys
    sys.path.insert(0,str(ROOT/'tests'));from c32_profile_guard import interference
    reports=[json.loads((batch/'cases'/c['id']/'accuracy/result.json').read_text()) for c in matrix]
    assert all(r['same_owned_context_on_case_entry'] for r in reports[1:])
    paths=list((batch/'profile').rglob('op_summary_*.csv'));assert len(paths)==1
    with paths[0].open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert all(float(x['Task Start Time(us)'])<=float(y['Task Start Time(us)']) for x,y in zip(rows,rows[1:]))
    cursor=0;completed=[]
    for case,r in zip(matrix,reports):
        assert case['expect_fast'] and not case.get('canary_strided')
        n=sum(3 if c['requested_chunk']==64 else 1 for c in r['calls'])
        indexes=list(range(cursor,cursor+n));part=rows[cursor:cursor+n];cursor+=n
        assert len(part)==n
        foreign=interference(audit,r['calls'])
        write(out/(case['id']+'-guard.json'),dict(foreign=foreign,original_plus_minus_2seconds=True));assert not foreign
        result=analyze(r,case,selector,package,part,ordered_synchronized=True)
        result.update(global_raw_csv=str(paths[0]),global_raw_row_indexes=indexes,same_process_dynamic_T=True)
        write(out/(case['id']+'.json'),result);completed.append(result)
    assert cursor==len(rows)
    summary=dict(scope=__doc__,cases=completed,raw_task_count=len(rows),all_raw_tasks_accounted=True,
        one_owned_context=True,physical_chip=selector,raw_task_call_timestamp_containment=False,
        assignment='serial synchronized complete-call task counts and exact ordered names, no row filtering',ATK=False)
    write(out/'summary.json',summary)
    print('SEQUENCE_COMPLETE',len(completed),'cases',len(rows),'all raw tasks',flush=True)
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('batch','matrix','expected-package','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();process(a.batch,json.loads(a.matrix.read_text()),a.expected_package,a.output)

if __name__=='__main__':main()
