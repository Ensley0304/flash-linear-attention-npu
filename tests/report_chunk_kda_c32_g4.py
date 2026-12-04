"""Offline G4 audit. G1 legacy JSON keys mean frozen current G3/G1 selection."""
import argparse,csv,hashlib,json,statistics,tarfile
from pathlib import Path
from c32_profile_guard import interference
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--a2',type=Path)
p.add_argument('--source-root',type=Path);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();root=a.root;read=lambda f:json.loads(f.read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def stat(rows,expected):
 v=[float(x['Task Duration(us)']) for x in rows];assert len(v)==5
 assert all(abs(x-y)<1e-9 for x,y in zip(v,expected['samples_us']))
 for x,k in ((min(v),'min_us'),(statistics.median(v),'median_us'),(max(v),'max_us')):assert abs(x-expected[k])<1e-9
def raw(batch):
 rows=[]
 for f in (root/batch/'all-cases').rglob('op_summary_*.csv'):rows+=list(csv.DictReader(f.open()))
 return rows
configs=['gl_base_on','g_ab_on','dgl_ab_on','old_base_off','dgl_ab_off','l_ab_on','dgl_ab_off','old_base_off']
reports={}
for batch,count in [('a-eight-v2',8),('b-eight-v2',8),('a-reverse-v3',8),('a-small-confirm-v3',2),('a-fp64-v2',2),('b-fp64-v2',2)]:
 rows=read(root/batch/'summary.json')['rows'];assert len(rows)==count
 if count==8:assert [x['config'] for x in rows]==configs
 stream=raw(batch);caps=[i for i,x in enumerate(stream) if x['Op Name']=='chunk_kda_c32_replay_capture'];assert len(caps)==count
 for row,cap in zip(rows,caps):
  r=read(root/batch/(row['case']+'.json'));assert row['valid']
  assert not interference(read(root/batch/'processes.json'),r['timing_windows'])
  assert r['g4_output_state_bytewise'] and r['g4_full_stream_bytewise'] and r['g4_added_epoch_bytes']==0
  assert r['device_name']=='Ascend910_9362' and r['physical_device_selector']=='13' and not r['timing_output_final_state']
  cfg=row['config'];plain=cfg.rsplit('_',1)[0];route=plain.rsplit('_',1)[0]
  baseline='chunk_kda_c32_prepare_ab_'+route+'_full' if plain.endswith('_ab') else 'chunk_kda_c32_replay_full' if route=='old' else 'chunk_kda_c32_replay_full_bridge_'+route
  if cfg.endswith('_on'):baseline='chunk_kda_c32_g3_'+plain+'_full'
  assert ('accepted_full' in r['loaded_objects'])==cfg.endswith('_on')
  end=[i for i in range(cap,len(stream)) if stream[i]['Op Name'].endswith('_ChunkKdaFwdFinalize_ChunkKdaFwdFinalize')][6]
  tasks=stream[cap-1:end+1];old=[x for x in tasks if x['Op Name']==baseline];new=[x for x in tasks if x['Op Name']=='chunk_kda_c32_g4_'+cfg+'_full']
  reverse=batch in ('a-reverse-v3','a-small-confirm-v3');assert (len(old),len(new))==((8,15) if reverse else (15,8))
  stat(old[3:8],row['G1']);stat(new[3:8],row['G4']);stat((new if reverse else old)[10:15],row['bracket'])
  assert {(x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in old+new}=={tuple(row['mapping'])}
  triple=tasks[-21:];suffix=('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize')
  assert all(x['Device_id']=='13' and x['Op Name'].endswith('_'+suffix[i%3]+'_'+suffix[i%3]) for i,x in enumerate(triple))
  sums=[sum(float(x['Task Duration(us)']) for x in triple[i:i+3]) for i in range(6,21,3)]
  assert all(abs(x-y)<1e-9 for x,y in zip(sums,row['C64']['samples_us']))
  for mode in ('h','ho'):
   bn='chunk_kda_c32_replay_'+mode if route=='old' else 'chunk_kda_c32_replay_'+mode+'_bridge_'+route
   if cfg.endswith('_on'):bn='chunk_kda_c32_g3_'+plain+'_'+mode
   for n,k in ((bn,'G1_'+mode),('chunk_kda_c32_g4_'+cfg+'_'+mode,'G4_'+mode)):
    matches=[x for x in tasks if x['Op Name']==n];assert len(matches)==8;stat(matches[3:8],row[k])
  precision=row['fresh_precision'] if batch.endswith('fp64-v2') else row['precision']
  assert precision['mixed_output']['result'] and precision['output']['nonfinite']==precision['state']['nonfinite']==0
 reports[batch]=rows
for name in ('a-short-v1','b-short-v2','a-var-init-v2','b-var-init-v2'):
 files=list((root/name).glob('h*.json'));assert len(files)==(30 if 'short' in name else 2)
 for f in files:
  x=read(f);assert x['g4_output_state_bytewise'] and x['g4_full_stream_bytewise']
for platform in [root]+([a.a2] if a.a2 else []):
 for item in read(platform/'object-manifest.json').values():assert sha(platform/item['archive_path'])==item['sha256']
 for side in ('a','b'):
  batch=platform/(side+('-score-check-v3' if platform==root else '-score-check-v2'))
  files=list(batch.glob('h*.json'));assert len(files)==8
  for f in files:
   x=read(f);values=x['full_T_score_uint8_hashes'];assert set(values)=={'baseline','g4_capture','g4_prepare'} and len(set(values.values()))==1
   assert x['full_T_score_bytes']==x['tokens']//32*x['heads']*32*1024
rebuilt=read(root/'recompile-receipt.json');assert len(rebuilt)==60
for n,digest in rebuilt.items():
 side=n.split('-v1/')[0];other=root/(side+'-rebuild-final')/Path(n).relative_to(side+'-v1')
 assert sha(root/n)==sha(other)==digest
component=read(root/'component-check-v3/component.json');assert len(component['rows'])==24 and all(x['all_fields_bytewise'] for x in component['rows'])
if a.a2:
 c=read(a.a2/'component-check-v4/component.json');assert len(c['rows'])==24
 for x in c['rows']:
  assert x['all_fields_bytewise']
  if x['pattern']=='signedzero':assert x['norm_zero_bits']['negative'] and x['norm_zero_bits']['positive']
decoded=read(root/'decoded-v5.json');assert len([x for x in decoded['cases'] if 'long-v5' in x['path']])==9
for case in decoded['cases']:
 assert case['sampled_cache_intervals_checked']==sum(x['lane']!=0 and x['order'] in (1,2) for x in case['rows'])
perturb=read(root/'trace-perturbation-final.json');assert len(perturb)==9
for x in perturb:
 assert all(len(x[k]['samples_us'])==5 for k in ('off','trace','off_again'))
assert read(root/'c64-manifest-check-final.json')['unchanged'] and read(root/'c64-manifest-check-final.json')['files_checked']==120
source={}
with tarfile.open(root/'source-final.tar') as t:
 for m in t:
  if m.isfile():
   digest=hashlib.sha256(t.extractfile(m).read()).hexdigest();source[m.name]=digest
   if a.source_root:assert sha(a.source_root/m.name)==digest,m.name
a.output.write_bytes(json.dumps(dict(rows=reports,source_files=source,auxiliary_state='original strict FP32 mixed failure unchanged',trace_scope=decoded['scope'],trace_perturbation=perturb,goal1p8=False),indent=2).encode())
print('G4 audited30 primary/fresh rows,64 short/init cases,A/B full-T score bytes,60 exact rebuilds,phase fields and original precision')
