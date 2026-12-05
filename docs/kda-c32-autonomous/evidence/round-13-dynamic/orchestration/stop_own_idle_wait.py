from pathlib import Path
import os,signal,subprocess
pid=3823452
cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
assert '/data/codex-kda-c32-autonomous-a3-20261205/source/scripts/kda_c32_autonomous/validate_state_map.py' in cmd
assert '--output /data/codex-kda-c32-autonomous-a3-20261205/native-dynamic-h8-c6-short-v15 ' in cmd
check=subprocess.run(['npu-smi','info','-t','proc-mem','-i','7','-c','0'],capture_output=True,text=True,check=True)
assert f'Process id:{pid} ' not in check.stdout and f'Process id: {pid} ' not in check.stdout
os.kill(pid,signal.SIGINT)
print('Interrupted only the verified own validator still waiting for idle, without an NPU context.')
