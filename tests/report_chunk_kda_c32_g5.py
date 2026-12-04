"""Offline exact-entry G5 audit; C0/C1/C2 and H/HO remain distinct."""
import argparse,csv,hashlib,json,statistics,tarfile
from pathlib import Path
from c32_profile_guard import interference
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--source-root',type=Path)
p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.root
read=lambda f:json.loads(f.read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
configs=['gl_base_on','g_ab_on','dgl_ab_on','old_base_off','dgl_ab_off','l_ab_on','dgl_ab_off','old_base_off']
def order(h,cfg):return int(cfg in ('g_ab_on','dgl_ab_on','dgl_ab_off') or cfg=='old_base_off' and h==4)
def stats(rows,reference):
 values=[float(x['Task Duration(us)']) for x in rows];assert len(values)==5
 assert values==reference['samples_us']
 assert min(values)==reference['min_us'] and max(values)==reference['max_us'] and statistics.median(values)==reference['median_us']
reports={}
for batch,count,physical in [('p1-eight-v1',8,'13'),('p1-eight-v2',8,'15'),('p2-eight-v2',8,'15'),
 ('p1-reverse-v2',4,'15'),('p2-reverse-v2',4,'15'),('p0-reverse-v2',2,'15'),
 ('p1-oldcore-v3',2,'15'),('p2-oldcore-v3',2,'15'),('p1-confirm-v4',1,'15'),('p2-confirm-v4',1,'15'),('p2-fp64-v4',2,'15'),('p2-source-control-v5',2,'15')]:
 rows=read(root/batch/'summary.json')['rows'];assert len(rows)==count
 stream=[]
 for f in (root/batch/'all-cases').rglob('op_summary_*.csv'):stream+=list(csv.DictReader(f.open()))
 caps=[i for i,x in enumerate(stream) if x['Op Name']=='chunk_kda_c32_replay_capture'];assert len(caps)==count
 for row,cap in zip(rows,caps):
  r=read(root/batch/(row['case']+'.json'));assert row['valid'] and not interference(read(root/batch/'processes.json'),r['timing_windows'])
  assert r['physical_device_selector']==physical and r['device_name']=='Ascend910_9362' and not r['timing_output_final_state']
  assert r['g4_output_state_bytewise'] and r['g4_full_stream_bytewise'] and r['g4_added_epoch_bytes']==0
  cfg=row['config'];o=order(r['heads'],cfg);policy=int(batch[1]);key=cfg+f'_o{o}_s1_p{policy}';assert key==row['g5_key']==r['g5_key']
  plain=cfg.rsplit('_',1)[0];route=plain.rsplit('_',1)[0]
  base='chunk_kda_c32_prepare_ab_'+route+'_full' if plain.endswith('_ab') else 'chunk_kda_c32_replay_full' if route=='old' else 'chunk_kda_c32_replay_full_bridge_'+route
  if cfg.endswith('_on'):base='chunk_kda_c32_g3_'+plain+'_full'
  if o:base='chunk_kda_c32_g4_'+cfg+'_full'
  assert ('current_full' in r['loaded_objects'])==bool(o)
  end=[i for i in range(cap,len(stream)) if stream[i]['Op Name'].endswith('_ChunkKdaFwdFinalize_ChunkKdaFwdFinalize')][6]
  tasks=stream[cap-1:end+1];old=[x for x in tasks if x['Op Name']==base];new=[x for x in tasks if x['Op Name']==f'chunk_kda_c32_g5_{key}_full']
  reverse='reverse' in batch or 'confirm' in batch
  assert (len(old),len(new))==((8,15) if reverse else (15,8))
  stats(old[3:8],row['G1']);stats(new[3:8],row['G4']);stats((new if reverse else old)[10:15],row['bracket'])
  assert {(x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in old+new}=={tuple(row['mapping'])}
  triple=tasks[-21:];suffix=('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize')
  assert all(x['Device_id']==physical and x['Op Name'].endswith('_'+suffix[i%3]+'_'+suffix[i%3]) for i,x in enumerate(triple))
  sums=[sum(float(x['Task Duration(us)']) for x in triple[i:i+3]) for i in range(6,21,3)];assert all(abs(x-y)<1e-8 for x,y in zip(sums,row['C64']['samples_us']))
  for mode in ('ho','h'):
   bn='chunk_kda_c32_replay_'+mode if route=='old' else 'chunk_kda_c32_replay_'+mode+'_bridge_'+route
   if cfg.endswith('_on'):bn='chunk_kda_c32_g3_'+plain+'_'+mode
   if o:bn='chunk_kda_c32_g4_'+cfg+'_'+mode
   for name,label in ((bn,'G1_'+mode),(f'chunk_kda_c32_g5_{key}_{mode}','G4_'+mode)):
    group=[x for x in tasks if x['Op Name']==name];assert len(group)==8;stats(group[3:8],row[label])
  if 'C1' in row:
   control_key=key.rsplit('_p',1)[0]+'_p0'
   for mode in ('full','ho','h'):
    label='C1' if mode=='full' else 'C1_'+mode
    if label not in row:continue # early rows predate the supplementary core controls
    group=[x for x in tasks if x['Op Name']==f'chunk_kda_c32_g5_{control_key}_{mode}'];assert len(group)==8;stats(group[3:8],row[label])
  if 'source_full' in row:
   ck=key.rsplit('_s',1)[0]+'_s0_p0'
   for mode in ('full','ho','h'):
    group=[x for x in tasks if x['Op Name']==f'chunk_kda_c32_g5_{ck}_{mode}'];assert len(group)==8;stats(group[3:8],row['source_'+mode])
  precision=row.get('fresh_precision',row['precision']);assert precision['mixed_output']['result']
  assert precision['output']['nonfinite']==precision['state']['nonfinite']==0
 reports[batch]=rows
for policy in (1,2):
 for name,count in ((f'p{policy}-short-v1',30),(f'p{policy}-var-init-v1',2),(f'p{policy}-score-check-v1',8)):
  files=list((root/name).glob('h*.json'));assert len(files)==count
  for f in files:
   r=read(f);assert r['g4_output_state_bytewise'] and r['g4_full_stream_bytewise']
   if 'score' in name:
    h=r['full_T_score_uint8_hashes'];assert set(h)=={'baseline','g4_capture','g4_prepare'} and len(set(h.values()))==1
    assert r['full_T_score_bytes']==r['tokens']//32*r['heads']*32*1024
rebuild=read(root/'recompile-receipt.json');assert len(rebuild)==115
for path,digest in rebuild.items():
 parts=Path(path).parts;other=root/(parts[0].replace('-v1','-rebuild-final'))/Path(*parts[1:]);assert sha(root/path)==sha(other)==digest
for item in read(root/'object-manifest.json').values():assert sha(root/item['archive_path'])==item['sha256']
c=read(root/'consumer-check-v2/summary.json');assert len(c['rows'])==10
assert all(x['output_state_uint8'] and x['physical_MIX']==1 and x['dual_AIV_real'] for x in c['rows'])
trace=read(root/'decoded-g5-v4.json');assert len(trace['cases'])==12
assert read(root/'c64-manifest-check-final.json')['unchanged']
source={}
with tarfile.open(root/'source-final.tar') as t:
 for m in t:
  if m.isfile():
   data=t.extractfile(m).read();source[m.name]=hashlib.sha256(data).hexdigest()
   if a.source_root:assert (a.source_root/m.name).read_bytes()==data,m.name
a.output.write_text(json.dumps(dict(rows=reports,source=source,trace_datasets=len(trace['cases']),auxiliary_state='original strict mixed failure unchanged',goal1p8=False),indent=2))
print('G5 audited44 valid rows, fixed tuples/C0-source/C1 controls,64 short/init,16 score streams,115 rebuilds and12 trace datasets')
