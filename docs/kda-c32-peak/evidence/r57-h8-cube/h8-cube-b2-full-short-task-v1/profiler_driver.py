#!/usr/bin/env python3
"""Guarded complete online State-map Task Duration, original C64 call sums, A/B/A."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import re
import time
from selected_contract import ROOT,read_cases
DRIVER_SOURCE=Path(__file__).read_bytes()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('build','baseline-build','output','profile-dir'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--case',default='h4-t16384-dense')
    p.add_argument('--reference-map-build',type=Path,help='same-context state-map A/B/A control instead of G5 timing')
    p.add_argument('--card',type=int,required=True);p.add_argument('--chip',type=int,required=True)
    p.add_argument('--dual',action='store_true')
    p.add_argument('--reverse-bracket',action='store_true')
    p.add_argument('--host-poison',action='store_true',help='copy identical poison bytes from CPU outside timing; avoids AICPU Fill dependency')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'profiler_driver.py').write_bytes(DRIVER_SOURCE)
    for build in (a.build,a.reference_map_build):
        if build and json.loads((build/'map-build.json').read_text()).get('trace_enabled'):
            raise RuntimeError('phase trace builds are diagnostic; use trace-off objects for Task Duration comparison')
    if a.profile_dir.exists() and any(a.profile_dir.rglob('op_summary_*.csv')):raise RuntimeError('use a fresh profile directory')
    sys.path.insert(0,str(ROOT/'tests'))
    from c32_profile_guard import collect,interference
    wait_begin=time.monotonic()
    while True:
        current=subprocess.run(['npu-smi','info','-t','proc-mem','-i',str(a.card),'-c',str(a.chip)],capture_output=True,text=True,check=True)
        if not re.search(r'Process id:\s*\d+',current.stdout):break
        if time.monotonic()-wait_begin>600:raise RuntimeError('bounded idle wait expired; no context opened')
        time.sleep(5)
    command=[sys.executable,str(Path(__file__).with_name('validate_peak_state_map.py')),'--build',str(a.build),
        '--baseline-build',str(a.baseline_build),'--output',str(a.output),'--case',a.case,
        '--card',str(a.card),'--chip',str(a.chip),'--wait-idle-seconds','600','--clean-idle-seconds','2.1','--c64','--skip-fp64']
    if a.reference_map_build:command += ['--reference-map-build',str(a.reference_map_build)]
    if a.dual:command += ['--dual']
    if a.reverse_bracket:command += ['--reverse-bracket']
    if a.host_poison:command += ['--host-poison']
    audit=collect(command,a.profile_dir,a.card,a.chip,profiler_options=['--task-time=l0','--ai-core=off'])
    result=json.loads((a.output/'result.json').read_text());windows=result['measurement_windows']
    strangers=interference(audit,windows)
    (a.output/'measurement-guard.json').write_text(json.dumps(dict(windows=windows,policy='existing guard; two-second padding',
        foreign_in_padded_windows=strangers,no_foreign_observed_in_padded_windows=not bool(strangers)),indent=2)+'\n')
    if strangers:raise RuntimeError('foreign PID inside measurement window; do not accept timing')
    csvs=list(a.profile_dir.rglob('op_summary_*.csv'))
    if len(csvs)!=1:raise RuntimeError('expected exactly one usable device CSV')
    case=next(c for c in read_cases()['cases'] if c['id']==a.case)
    item=next(x for x in json.loads((a.build/'map-build.json').read_text())['objects'] if x['key']==case['key'])
    summary=[sys.executable,str(Path(__file__).with_name('summarize_msprof.py')),'--csv',str(csvs[0]),
        '--case',a.case,'--output',str(a.output/'task-summary.json'),'--candidate-entry',item['entry'],
        '--candidate-blocks','20','--bracket-baseline']
    if a.reference_map_build:
        ref=next(x for x in json.loads((a.reference_map_build/'map-build.json').read_text())['objects'] if x['key']==case['key'])
        summary += ['--baseline-entry',ref['entry'],'--baseline-blocks','20']
    if a.reverse_bracket:summary+=['--reverse-bracket']
    subprocess.run(summary,check=True)


if __name__=='__main__':main()
