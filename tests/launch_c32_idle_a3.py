"""Choose a healthy empty physical A3 chip; guard rechecks before profiling."""
import argparse,json,os,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('command',nargs=argparse.REMAINDER)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);assert a.command
if a.command[0]=='--':a.command=a.command[1:]
audit=[];chosen=None
# NPU card4 has an alarm on its other chip; keep both outside this list.
for phy in (7,1,3,5,11,15,13,12,10,6,4,2,0,14):
 card,chip=phy//2,phy%2
 proc=subprocess.run(['npu-smi','info','-t','proc-mem','-i',str(card),'-c',str(chip)],capture_output=True,text=True)
 if proc.returncode or 'Process id:' in proc.stdout+proc.stderr:
  audit.append(dict(phy=phy,available=False));continue
 health=subprocess.run(['npu-smi','info','-t','health','-i',str(card),'-c',str(chip)],capture_output=True,text=True)
 good=health.returncode==0 and 'Health Status' in health.stdout and ': OK' in health.stdout
 audit.append(dict(phy=phy,available=good,health=health.stdout+health.stderr))
 if good:chosen=phy;break
assert chosen is not None,('no healthy idle A3 chip',audit)
cmd=a.command+['--card',str(chosen//2),'--chip',str(chosen%2),'--output',str(a.output)]
env=os.environ.copy();env['ASCEND_RT_VISIBLE_DEVICES']=str(chosen)
(a.output/'launch.json').write_text(json.dumps(dict(physical=chosen,card=chosen//2,chip=chosen%2,command=cmd,inventory=audit),indent=2))
print('SELECTED physical',chosen,'card/chip',chosen//2,chosen%2,flush=True)
raise SystemExit(subprocess.run(cmd,env=env).returncode)
