"""Independent G3 completion-observed frames; no cross-core clock subtraction."""
import argparse,json,struct
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();cases=[]
for path in sorted(a.root.rglob('h*.json')):
 # v2 delay fixtures did not enforce both input-order windows; not acceptance evidence.
 if any(x in path.parts for x in ('delay-corr-check-v2','delay-solve-check-v2')):continue
 r=json.loads(path.read_text())
 if r.get('g3_trace_schema')!=1:continue
 assert r['g3_output_state_bytewise'] and r['g3_full_stream_bytewise'] and r['g3_trace_ring_suffix_bytewise']
 blob=path.with_suffix('.g3_full.operand.bin').read_bytes();assert len(blob)==r['g3_trace_bytes']
 rows=[]
 for i in range(len(blob)//1024):
  w=[struct.unpack_from('<I',blob,i*1024+j//8*128+j%8*4)[0] for j in range(64)]
  if not w[0]:continue
  assert w[0]==0x47335949
  coord=i//9;sample=i%9;lane=coord%3;coord//=3;group=coord%r['blocks'];coord//=r['blocks'];head=coord%r['heads'];seq=coord//r['heads']
  assert w[1:6]==[seq,head,w[3],group,lane]
  chunk=w[3];assert sample==(chunk if chunk<4 else chunk-4 if 8<=chunk<12 else 8)
  assert w[6:8]==[chunk%4,chunk&1]
  rows.append(dict(seq=seq,head=head,chunk=chunk,group=group,lane=lane,words=w))
 cube=[x for x in rows if x['lane']==0]
 forced=[x for x in cube if x['chunk']==8]
 corr_first=sum(bool(x['words'][21]) and x['words'][22]<x['words'][8] for x in forced)
 m_first=sum(bool(x['words'][19]) and not (x['words'][25] and x['words'][26]) for x in forced)
 if 'delay-solve-check' in str(path):assert len(forced)==corr_first==8,(path,corr_first,len(forced))
 if 'delay-corr-check' in str(path):assert len(forced)==m_first==8,(path,m_first,len(forced))
 cases.append(dict(path=str(path.relative_to(a.root)),rows=rows,Corr_DMA_complete_before_solve=corr_first,M_DMA_complete_before_both_Corr_ready=m_first))
assert cases
a.output.write_bytes(json.dumps(dict(cases=cases,scope='perturbed local issue/completion-observed; no cross-clock difference or busy claims'),indent=2).encode())
print([(x['path'],x['Corr_DMA_complete_before_solve'],x['M_DMA_complete_before_both_Corr_ready']) for x in cases])
