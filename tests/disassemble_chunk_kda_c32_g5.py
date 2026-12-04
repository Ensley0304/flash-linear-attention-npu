"""Static instruction sites, explicitly not dynamic per-call counts."""
import argparse,json,re,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root;out=root/'disasm-final';out.mkdir(exist_ok=True)
tool=shutil.which('llvm-objdump');assert tool
rows=[]
for policy in (0,1,2):
 for obj in sorted((root/f'p{policy}-v1').glob('*/full.o')):
  result=subprocess.run([tool,'-d',str(obj)],text=True,capture_output=True,check=True).stdout
  (out/(f'p{policy}_'+obj.parent.name+'.asm')).write_text(result)
  rows.append(dict(policy=policy,key=obj.parent.name,path=str(obj),
   MMAD=len(re.findall(r'\bMMAD\b',result)),FIX=len(re.findall(r'\bFIX_L0C_TO_\w+',result)),
   LOAD_2D=len(re.findall(r'\bLOAD_L1_TO_L0[AB]_2D\b',result))))
assert len(rows)==21
for spec in {r['key'].rsplit('_p',1)[0] for r in rows}:
 group=[r for r in rows if r['key'].rsplit('_p',1)[0]==spec]
 assert len(group)==3 and len({r['MMAD'] for r in group})==1 and all(r['FIX']>0 for r in group)
(root/'disassembly-final.json').write_text(json.dumps(dict(tool=tool,scope='static sites, not dynamic request count',rows=rows),indent=2))
print('G5 static disassembly',len(rows),[(r['key'],r['MMAD'],r['FIX'],r['LOAD_2D']) for r in rows])
