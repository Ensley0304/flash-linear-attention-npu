"""Private fixed-resource V128 lag A/B/A; task time and wall kept separate."""
import argparse
import csv
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

p = argparse.ArgumentParser()
for key in ('old', 'bulk', 'slots', 'bridges', 'candidate', 'output'):
    p.add_argument('--' + key, type=Path, required=True)
p.add_argument('--pool', type=Path)
p.add_argument('--pool-side', action='store_true')
p.add_argument('--worker', action='store_true')
p.add_argument('--short', action='store_true')
p.add_argument('--trace', action='store_true', help='instrumented fixed8 objects; not production performance')
p.add_argument('--trace-reference', type=Path, help='same-context uninstrumented fixed8 objects before each trace case')
p.add_argument('--reverse', action='store_true')
p.add_argument('--allow-a2-pool', action='store_true')
p.add_argument('--card', type=int, required=True)
p.add_argument('--chip', type=int, required=True)
p.add_argument('--fp64-reference-dir', type=Path)
p.add_argument('--mixed-case-file', type=Path)
p.add_argument('--c64', action='store_true')
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
cases = [(32*n, initial) for n in (1, 2, 3, 5, 9) for initial in (False, True)] if a.short else [(16384, False), (131072, False)]
case_runs = [(t,initial,trace,directory) for t,initial in cases for trace,directory in
             ([(False,a.trace_reference),(True,a.candidate)] if a.trace_reference else [(a.trace,a.candidate)])]
if a.worker:
    import check_chunk_kda_c32_replay as harness
    for tokens, initial, trace, directory in case_runs:
        label = f't{tokens}-' + ('initial' if initial else 'zero')
        if a.trace_reference:label += '-trace' if trace else '-plain'
        sys.argv = ['output-lag', '--directory', str(a.old), '--full-bulk-directory', str(a.bulk),
                    '--slot-directory', str(a.slots), '--bridge-directory', str(a.bridges),
                    '--bridge-configs', 'dl', 'dgl', '--pool-poison-check', '--sync-base',
                    '--heads', '8', '--tokens', str(tokens), '--repeat', '1' if a.short else '5',
                    '--result', str(a.output / (label + '.json'))]
        if a.pool_side:
            assert a.pool
            sys.argv += ['--pool-directory', str(a.pool), '--pool-schedule-directory', str(directory),
                         '--pool-lag', '--pool-lag-compare']
        else:
            sys.argv += ['--fixed8-directory', str(directory), '--fixed8-compare']
        if a.reverse:
            sys.argv += ['--lag-reverse']
        if trace:
            assert not a.pool_side
            sys.argv += ['--fixed8-trace']
        if initial:
            sys.argv += ['--initial']
        if a.allow_a2_pool:
            sys.argv += ['--allow-a2-pool']
        if not a.short:
            if a.fp64_reference_dir:
                sys.argv += ['--fp64-reference-dir', str(a.fp64_reference_dir)]
            if a.mixed_case_file:
                sys.argv += ['--mixed-case-file', str(a.mixed_case_file)]
            if a.c64:
                sys.argv += ['--c64']
        print('BEGIN', label, flush=True)
        harness.main()
        print('END', label, flush=True)
    raise SystemExit(0)

assert not a.short, 'short correctness is an unprofiled --worker run'

def occupancy(label):
    r = subprocess.run(['npu-smi', 'info', '-t', 'proc-mem', '-i', str(a.card), '-c', str(a.chip)],
                       text=True, capture_output=True, check=True)
    text = r.stdout + r.stderr
    (a.output / (label + '.occupancy.txt')).write_text(text)
    return [int(x) for x in re.findall(r'Process id:\s*(\d+)', text)]

def ancestors(pid):
    seen = set()
    while pid > 1 and pid not in seen:
        seen.add(pid)
        try:
            pid = int(Path(f'/proc/{pid}/stat').read_text().split(') ')[1].split()[1])
        except (FileNotFoundError, ValueError):
            break
    return seen

assert not occupancy('before'), 'target chip occupied'
audit, invalid = [], []
with (a.output / 'profile.log').open('w') as log:
    cmd = [sys.executable, __file__, *sys.argv[1:], '--worker']
    proc = subprocess.Popen(['msprof', '--application=' + shlex.join(cmd),
                             '--output=' + str(a.output / 'all-cases'), '--aic-metrics=PipeUtilization'],
                            stdout=log, stderr=subprocess.STDOUT)
    start, counter = time.monotonic(), 0
    while proc.poll() is None:
        for pid in occupancy(f'during-{counter}'):
            own = proc.pid in ancestors(pid)
            try:
                command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
            except FileNotFoundError:
                command = 'exited before attribution'
            audit.append(dict(pid=pid, own=own, command=command, time_s=time.monotonic()-start,observed_monotonic=time.monotonic()))
            if not own:
                invalid.append(pid)
        counter += 1
        if time.monotonic()-start > 1800:
            proc.terminate()
            proc.wait()
            raise TimeoutError('output-lag profiling')
        time.sleep(2)
    rc = proc.returncode
for pid in occupancy('after'):
    if not any(x['pid'] == pid and x['own'] for x in audit):
        invalid.append(pid)
(a.output / 'processes.json').write_text(json.dumps(audit, indent=2))
assert rc == 0, rc
raw = []
for path in (a.output / 'all-cases').rglob('op_summary_*.csv'):
    raw += list(csv.DictReader(path.open()))
captures = [i for i, x in enumerate(raw) if x['Op Name'] == 'chunk_kda_c32_replay_capture']
assert len(captures) == len(case_runs), len(captures)

def stats(tasks):
    values = [float(x['Task Duration(us)']) for x in tasks]
    assert len(values) == 5
    return dict(samples_us=values, median_us=statistics.median(values), min_us=min(values), max_us=max(values))

rows = []
for j, (tokens, initial, trace, directory) in enumerate(case_runs):
    label = f't{tokens}-zero'
    if a.trace_reference:label += '-trace' if trace else '-plain'
    tasks = raw[captures[j]:captures[j+1] if j+1 < len(captures) else len(raw)]
    result = json.loads((a.output / (label + '.json')).read_text())
    if a.pool_side:
        sequence = ['pool12', 'pool12_full', 'pool12_lag', 'pool12_full', 'pool12', 'pool12_ho', 'pool12_h']
        if a.reverse:
            sequence = ['pool12_lag', 'pool12_full', 'pool12', 'pool12_full', 'pool12_lag', 'pool12_ho', 'pool12_h']
        blocks = 20
    else:
        sequence = ['bridge_dgl_full', 'fixed8_full', 'fixed8_lag', 'fixed8_full', 'bridge_dgl_full',
                    'fixed8_ho', 'fixed8_lag_ho', 'fixed8_h', 'fixed8_lag_h']
        if a.reverse:
            sequence = ['fixed8_lag', 'fixed8_full', 'bridge_dgl_full', 'fixed8_full', 'fixed8_lag',
                        'fixed8_ho', 'fixed8_lag_ho', 'fixed8_h', 'fixed8_lag_h']
        blocks = 16
        assert result['fixed8_output_state_prepared_bytewise']
    groups = {key: [x for x in tasks if x['Op Name'] == 'chunk_kda_c32_' +
                   ('replay_full_bridge_dgl' if key == 'bridge_dgl_full' else key)] for key in set(sequence)}
    # Each mode has one exported-state correctness launch, then warm2/repeat5
    # per occurrence. No name-substring matching or cross-build task merging.
    for key, records in groups.items():
        assert len(records) == 1 + 7*sequence.count(key), (key, len(records))
    mapping = {(x['Device_id'], x['Block Num'], x['Mix Block Num']) for v in groups.values() for x in v}
    assert mapping == {(os.environ['ASCEND_RT_VISIBLE_DEVICES'], str(blocks), str(2*blocks))}, mapping
    consumed, measured = {}, {}
    for key in sequence:
        count = consumed.get(key, 0)
        name = key + ('_again' if count else '')
        measured[name] = stats(groups[key][1 + count*7 + 2:1 + (count+1)*7])
        consumed[key] = count + 1
    windows=result['timing_windows'];begin=min(x['begin_monotonic'] for x in windows);end=max(x['end_monotonic'] for x in windows)
    interference=[x for x in audit if not x['own'] and begin-2<=x['observed_monotonic']<=end+2]
    if invalid and not any(not x['own'] for x in audit):interference=[dict(reason='unattributed post-run PID',pids=invalid)]
    rows.append(dict(case=label, valid=not interference, reverse=a.reverse, trace=trace, device=result['device_name'],
                     external_or_unknown_observations=interference,timing_window_monotonic=[begin,end],
                     mapping=list(mapping)[0], timing_output_final_state=result['timing_output_final_state'],
                     loaded_objects=result['loaded_objects'], modes=measured, result_file=str(a.output/(label+'.json'))))
(a.output / 'summary.json').write_text(json.dumps(rows, indent=2))
print(json.dumps(rows), flush=True)
assert all(x['valid'] for x in rows),[x['case'] for x in rows if not x['valid']]
