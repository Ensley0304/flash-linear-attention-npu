"""Private per-chip msprof collection; never treat foreign cleanup as ours."""
import json
import re
import shlex
import subprocess
import time
from pathlib import Path

def collect(command,output,card,chip,timeout=1800):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    def occupancy(label):
        r=subprocess.run(['npu-smi','info','-t','proc-mem','-i',str(card),'-c',str(chip)],text=True,capture_output=True,check=True)
        text=r.stdout+r.stderr;(output/(label+'.occupancy.txt')).write_text(text)
        return [int(x) for x in re.findall(r'Process id:\s*(\d+)',text)]
    def ancestors(pid):
        seen=set()
        while pid>1 and pid not in seen:
            seen.add(pid)
            try:pid=int(Path(f'/proc/{pid}/stat').read_text().split(') ')[1].split()[1])
            except (FileNotFoundError,ValueError):break
        return seen
    assert not occupancy('before'),'chip occupied'
    audit=[]
    with (output/'profile.log').open('w') as log:
        proc=subprocess.Popen(['msprof','--application='+shlex.join(command),'--output='+str(output/'all-cases'),
                               '--aic-metrics=PipeUtilization'],stdout=log,stderr=subprocess.STDOUT)
        start=time.monotonic();counter=0
        while proc.poll() is None:
            for pid in occupancy(f'during-{counter}'):
                own=proc.pid in ancestors(pid)
                try:cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
                except FileNotFoundError:cmd='exited before attribution'
                audit.append(dict(pid=pid,own=own,command=cmd,observed_monotonic=time.monotonic()))
            counter+=1
            if time.monotonic()-start>timeout:proc.terminate();proc.wait();raise TimeoutError('private profiler')
            time.sleep(2)
    for pid in occupancy('after'):
        if not any(x['pid']==pid and x['own'] for x in audit):
            audit.append(dict(pid=pid,own=False,command='unknown post-run process',observed_monotonic=time.monotonic()))
    (output/'processes.json').write_text(json.dumps(audit,indent=2))
    assert proc.returncode==0,proc.returncode
    return audit

def interference(audit,windows):
    begin=min(x['begin_monotonic'] for x in windows);end=max(x['end_monotonic'] for x in windows)
    return [x for x in audit if not x['own'] and begin-2<=x['observed_monotonic']<=end+2]
