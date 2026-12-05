#!/usr/bin/env python3
"""Serial six-pattern component gates, bounded idle waits, no FULL timing."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','build','context','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--jobs',type=int,default=640)
    a=p.parse_args();physical=int(os.environ['ASCEND_RT_VISIBLE_DEVICES']);card,chip=divmod(physical,2)
    a.output.mkdir(parents=True,exist_ok=True)
    for dual in (False,True):
        for pattern in ('random','zero','basis'):
            name=('dual-' if dual else 'bf16-')+pattern
            command=[sys.executable,str(Path(__file__).with_name('check_state_map_probe.py')),
                '--build',str(a.build),'--shim',str(a.base/'baseline-build/libreplay_acl.so'),
                '--context',str(a.context),'--output',str(a.output/name),'--jobs',str(a.jobs),
                '--pattern',pattern,'--card',str(card),'--chip',str(chip)]
            if dual:command += ['--dual']
            with (a.output/(name+'.log')).open('w') as log:
                result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=690)
            print(name,'exit',result.returncode,flush=True)
            if result.returncode:
                print('\n'.join((a.output/(name+'.log')).read_text().splitlines()[-15:]),flush=True)
                raise SystemExit(result.returncode)
    print('Six component gates complete; no FULL or performance acceptance implied',flush=True)


if __name__=='__main__':main()
