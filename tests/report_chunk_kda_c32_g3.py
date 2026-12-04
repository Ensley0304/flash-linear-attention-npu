"""Recompute private G3 raw task samples, exact hashes and both order proofs."""
import argparse,csv,hashlib,json,statistics,tarfile
from pathlib import Path
from c32_profile_guard import interference
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True)
p.add_argument('--source-root',type=Path);a=p.parse_args();root=a.root
read=lambda f:json.loads(f.read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for n,digest in read(root/'recompile-receipt.json').items():
 assert sha(root/n)==sha(root/'rebuild-v3'/Path(n).relative_to('g3-v1'))==digest
for x in read(root/'object-manifest.json').values():assert sha(root/x['archive_path'])==x['sha256']
def stat(rows,expect):
 v=[float(x['Task Duration(us)']) for x in rows];assert len(v)==5
 assert all(abs(x-y)<1e-9 for x,y in zip(v,expect['samples_us']))
 assert all(abs(x-expect[k])<1e-9 for x,k in ((statistics.median(v),'median_us'),(min(v),'min_us'),(max(v),'max_us')))
for batch,count in (('short-v1',30),('var-init-v2',2)):
 assert read(root/batch/'summary.json')['short_cases']==count
 for f in (root/batch).glob('h*.json'):
  r=read(f);assert r['g3_output_state_bytewise'] and r['g3_full_stream_bytewise'] and r['g3_added_epoch_bytes']==0
reports={}
for batch,count in (('eight-v1',8),('reverse-v2',4)):
 rows=read(root/batch/'summary.json')['rows'];assert len(rows)==count
 raw=[]
 for f in (root/batch/'all-cases').rglob('op_summary_*.csv'):raw+=list(csv.DictReader(f.open()))
 caps=[i for i,x in enumerate(raw) if x['Op Name']=='chunk_kda_c32_replay_capture'];assert len(caps)==count
 for row,cap in zip(rows,caps):
  r=read(root/batch/(row['case']+'.json'))
  assert row['valid'] and not interference(read(root/batch/'processes.json'),r['timing_windows'])
  assert r['g3_output_state_bytewise'] and r['g3_full_stream_bytewise'] and not r['timing_output_final_state']
  assert r['g3_added_epoch_bytes']==0 and r['device_name']=='Ascend910_9362'
  route=row['config'].rsplit('_',1)[0]
  name='chunk_kda_c32_prepare_ab_'+route+'_full' if row['config'].endswith('_ab') else 'chunk_kda_c32_replay_full' if route=='old' else 'chunk_kda_c32_replay_full_bridge_'+route
  end=[i for i in range(cap,len(raw)) if raw[i]['Op Name'].endswith('_ChunkKdaFwdFinalize_ChunkKdaFwdFinalize')][6]
  tasks=raw[cap-1:end+1];old=[x for x in tasks if x['Op Name']==name];new=[x for x in tasks if x['Op Name']=='chunk_kda_c32_g3_'+row['config']+'_full']
  assert (len(old),len(new))==((15,8) if batch=='eight-v1' else (8,15))
  stat(old[3:8],row['G1']);stat(new[3:8],row['G3']);stat((old if batch=='eight-v1' else new)[10:15],row['bracket'])
  assert {(x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in old+new}=={tuple(row['mapping'])}
  triple=tasks[-21:];suffix=('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize')
  assert all(x['Op Name'].endswith('_'+suffix[i%3]+'_'+suffix[i%3]) and x['Device_id']==r['physical_device_selector'] for i,x in enumerate(triple))
  sums=[sum(float(x['Task Duration(us)']) for x in triple[i:i+3]) for i in range(6,21,3)]
  assert all(abs(x-y)<1e-9 for x,y in zip(sums,row['C64']['samples_us']))
  for mode in ('h','ho'):
   bn='chunk_kda_c32_replay_'+mode if route=='old' else f'chunk_kda_c32_replay_{mode}_bridge_{route}'
   for name,key in ((bn,'G1_'+mode),(f"chunk_kda_c32_g3_{row['config']}_{mode}",'G3_'+mode)):
    group=[x for x in tasks if x['Op Name']==name];assert len(group)==8
    stat(group[3:8],row[key])
  assert row['precision']['mixed_output']['result'] and row['precision']['output']['nonfinite']==row['precision']['state']['nonfinite']==0
 reports[batch]=rows
assert [x['config'] for x in reports['eight-v1']]==['gl_base','g_ab','dgl_ab','old_base','dgl_ab','l_ab','dgl_ab','old_base']
assert read(root/'c64-manifest-check-v3.json')['files_checked']==120 and read(root/'c64-manifest-check-v3.json')['unchanged']
decoded=read(root/'decoded-v3.json');assert len(decoded['cases'])==12
assert all(x['Corr_DMA_complete_before_solve']==8 for x in decoded['cases'] if 'delay-solve-check' in x['path'])
assert all(x['M_DMA_complete_before_both_Corr_ready']==8 for x in decoded['cases'] if 'delay-corr-check' in x['path'])
sources={}
with tarfile.open(root/'source-v3.tar') as t:
 for m in t:
  if m.isfile():
   digest=hashlib.sha256(t.extractfile(m).read()).hexdigest();sources[m.name]=digest
   if a.source_root:assert sha(a.source_root/m.name)==digest,m.name
a.output.write_bytes(json.dumps(dict(rows=reports,source_files=sources,mechanism_scope=decoded['scope'],full_instruction_sim=False),indent=2).encode())
print('verified8 forward+4 reverse raw tuples,32 short cases,12 invariant traces,25 rebuilds and actual object hashes')
