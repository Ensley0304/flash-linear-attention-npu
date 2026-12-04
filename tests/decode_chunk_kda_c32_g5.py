"""Decode per-actor G5 leases; issue and observed completion are distinct."""
import argparse,json,struct
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--replacements',type=Path);a=p.parse_args();reports=[]
replacements=json.loads(a.replacements.read_text()) if a.replacements else {}
for path in sorted(a.root.rglob('h*.json')):
 if str(path.relative_to(a.root)).replace('\\','/') in replacements:continue
 r=json.loads(path.read_text())
 if r.get('g5_trace_schema')!=2:continue
 assert r['g4_output_state_bytewise'] and r['g4_full_stream_bytewise'] and r['g5_trace_ring_suffix_bytewise']
 blob=path.with_suffix('.g4_full.operand.bin').read_bytes();assert len(blob)==r['g5_trace_bytes']
 rows=[]
 for i in range(len(blob)//1024):
  w=[struct.unpack_from('<I',blob,i*1024+j//8*128+j%8*4)[0] for j in range(64)]
  if w[0]==0:continue
  assert w[0]==0x47355350
  cell=i//18;sample=i%18;lane=cell%3;cell//=3;group=cell%r['blocks'];cell//=r['blocks'];head=cell%r['heads'];seq=cell//r['heads']
  assert w[1:5]==[seq,head,group,lane] and group%2==1
  chunk,chunks,policy=w[5:8];assert chunks==(r['cu'][seq+1]-r['cu'][seq])//32
  expected=chunk if chunk<17 else 17
  assert sample==w[15]==expected and 0<=chunk<chunks
  if lane:
   assert w[16] and w[17] and w[18]
   assert ((w[17]-w[16])&0xffffffff)<1<<31 and ((w[18]-w[17])&0xffffffff)<1<<31
  else:
   mask=0 if chunk==0 else (1 if policy==0 else 3 if policy==1 else 7)
   assert w[11]==mask,(path,chunk,w[11],mask)
   for slot in range(3):
    cached=bool(mask&(1<<slot));at=16+8*slot
    assert w[at+6]==int(not cached),(path,chunk,slot,'duplicate/missing current LOAD',w[at+6])
    assert bool(w[at])==bool(w[at+1])==(not cached)
    assert w[56+slot]==0x010101,(path,chunk,slot,'ready/consume/release count')
    if cached:assert w[at+5]==chunk,(path,slot,'cache generation mismatch',w[at+5],chunk)
   future=chunk+1<chunks
   assert w[46:49]==[int(future),int(future and policy>0),int(future and policy==2)]
   next_mask=(1 if policy==0 else 3 if policy==1 else 7) if future else 0
   assert w[55]==next_mask
   assert w[40] and w[41] and w[42] and w[43] and w[44] and w[45]
   if future:assert w[52],(path,chunk,'next LOAD completion observation missing')
  rows.append(dict(seq=seq,head=head,group=group,lane=lane,chunk=chunk,policy=policy,words=w))
 # Every task has all18 sampled chunks at these model lengths. One AIC and
 # two actual consumer AIV actors per value part; no producer rows expected.
 factor=2 if r['quartet'] else 1
 assert len(rows)==(len(r['cu'])-1)*r['heads']*factor*18*3,(path,len(rows))
 reports.append(dict(path=str(path.relative_to(a.root)),rows=rows,scope='scalar issue timestamps and post-state completion observed upper bounds; not busy or cross-core duration'))
assert reports
a.output.write_text(json.dumps(dict(cases=reports,excluded_originals=replacements),indent=2));print('G5 decoded datasets',len(reports),'each logical operand once; ready/consume/release balanced')
