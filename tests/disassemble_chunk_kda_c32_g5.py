"""Static instruction sites, explicitly not dynamic per-call counts."""
import argparse,hashlib,json,re,shutil,struct,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root;out=root/'disasm-final';out.mkdir(exist_ok=True)
tool=shutil.which('llvm-objdump');assert tool
rows=[]
def vector_resource(path):
 data=path.read_bytes();assert data[:6]==b'\x7fELF\x02\x01'
 start=struct.unpack_from('<Q',data,0x28)[0];stride,count,strings=struct.unpack_from('<HHH',data,0x3a)
 sections=[struct.unpack_from('<IIQQQQIIQQ',data,start+i*stride) for i in range(count)]
 content=lambda s:data[s[4]:s[4]+s[5]]
 names=content(sections[strings]);name=lambda offset:names[offset:].split(b'\0',1)[0].decode()
 stack=next(content(s).hex() for s in sections if name(s[0])=='.ascend.stack.size.record')
 found=[]
 for s in sections:
  if s[1]!=2:continue
  strings_data=content(sections[s[6]])
  for at in range(s[4],s[4]+s[5],s[9]):
   n,info,other,section,value,size=struct.unpack_from('<IBBHQQ',data,at)
   symbol=strings_data[n:].split(b'\0',1)[0].decode()
   if symbol.endswith('_mix_aiv') and info&15==2:
    code=content(sections[section])[value:value+size];found.append(dict(symbol=symbol,bytes=size,sha256=hashlib.sha256(code).hexdigest()))
 assert len(found)==1
 return dict(vector=found[0],stack_record_raw_hex=stack)
for policy in (0,1,2):
 for obj in sorted((root/f'p{policy}-v1').glob('*/full.o')):
  result=subprocess.run([tool,'-d',str(obj)],text=True,capture_output=True,check=True).stdout
  (out/(f'p{policy}_'+obj.parent.name+'.asm')).write_text(result)
  rows.append(dict(policy=policy,key=obj.parent.name,path=str(obj),resource=vector_resource(obj),
   MMAD=len(re.findall(r'\bMMAD\b',result)),FIX=len(re.findall(r'\bFIX_L0C_TO_\w+',result)),
   LOAD_2D=len(re.findall(r'\bLOAD_L1_TO_L0[AB]_2D\b',result))))
assert len(rows)==21
for spec in {r['key'].rsplit('_p',1)[0] for r in rows}:
 group=[r for r in rows if r['key'].rsplit('_p',1)[0]==spec]
 assert len(group)==3 and len({r['MMAD'] for r in group})==1 and all(r['FIX']>0 for r in group)
baselines=[]
for f in sorted((root/'p1-eight-v2').glob('h*.json')):
 r=json.loads(f.read_text());cfg=r['g4_config'];plain=cfg.rsplit('_',1)[0];route=plain.rsplit('_',1)[0]
 mode='current_full' if 'current_full' in r['loaded_objects'] else 'accepted_full' if 'accepted_full' in r['loaded_objects'] else 'full' if route=='old' else 'bridge_'+route+'_full'
 old=vector_resource(Path(r['loaded_objects'][mode]['path']))
 key=r['g5_key'].rsplit('_p',1)[0]+'_p0';new=next(x['resource'] for x in rows if x['key']==key)
 baselines.append(dict(case=f.stem,baseline_path=r['loaded_objects'][mode]['path'],
  vector_code_identical=old['vector']['sha256']==new['vector']['sha256'],old=old,new=new))
source_control=[]
for obj in sorted((root/'source-control-v1').glob('*/full.o')):
 resource=vector_resource(obj);key=obj.parent.name.replace('_s0_','_s1_');slots=next(r['resource'] for r in rows if r['key']==key)
 source_control.append(dict(path=str(obj),resource=resource,vector_equals_slots=resource['vector']['sha256']==slots['vector']['sha256']))
assert len(source_control)==2 and all(x['vector_equals_slots'] for x in source_control)
(root/'disassembly-final.json').write_text(json.dumps(dict(tool=tool,scope='static sites, not dynamic request count',rows=rows,baseline_resources=baselines,source_control=source_control),indent=2))
print('G5 static disassembly',len(rows),[(r['key'],r['MMAD'],r['FIX'],r['LOAD_2D']) for r in rows])
print('AIV code identity per tuple',[(spec,len({r['resource']['vector']['sha256'] for r in rows if r['key'].rsplit('_p',1)[0]==spec})) for spec in sorted({r['key'].rsplit('_p',1)[0] for r in rows})])
print('AIV C0/C1 identity',[(x['case'],x['vector_code_identical']) for x in baselines])
