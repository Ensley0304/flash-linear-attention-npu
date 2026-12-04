"""G4 fixed mapping; exact G1 selection versus independent Y input DMA."""
import argparse,csv,json,statistics,sys
from pathlib import Path
from c32_profile_guard import collect,interference

CASES=((4,16384,False,'gl_base_on'),(4,16384,True,'g_ab_on'),
       (4,131072,False,'dgl_ab_on'),(4,131072,True,'old_base_off'),
       (8,16384,False,'dgl_ab_off'),(8,16384,True,'l_ab_on'),
       (8,131072,False,'dgl_ab_off'),(8,131072,True,'old_base_off'))
p=argparse.ArgumentParser()
for k in ('old','bulk','slots','bridges','selected','g4','accepted','output'):p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--g4-baseline',type=Path,required=True);p.add_argument('--policy',type=int,choices=(0,1,2),required=True)
p.add_argument('--slot-control',type=Path);p.add_argument('--production',type=Path);p.add_argument('--source-control',type=Path)
p.add_argument('--trace-off',type=Path);p.add_argument('--score-dump',type=Path);p.add_argument('--score-reference',type=Path)
p.add_argument('--case-indices',type=int,nargs='+')
p.add_argument('--trace-case-indices',type=int,nargs='+')
p.add_argument('--confirm',action='store_true',help='reverse confirmation of four first-pass positive cases')
p.add_argument('--worker',action='store_true');p.add_argument('--short',action='store_true')
p.add_argument('--reuse-collection',action='store_true',help='reparse immutable raw/PID/JSON after a report-only failure; no device rerun')
p.add_argument('--reverse',action='store_true');p.add_argument('--first-long',action='store_true')
p.add_argument('--trace',action='store_true',help='short native/quartet and model varlen; instrumented only')
p.add_argument('--trace-native-only',action='store_true')
p.add_argument('--trace-long',action='store_true',help='same sparse schema at actual long model length')
p.add_argument('--var-initial',action='store_true',help='additional legal nonzero initial-state task-reset gate')
p.add_argument('--fp64-reference',type=Path);p.add_argument('--case-file',type=Path)
p.add_argument('--precision',type=Path,help='exact unchanged golden receipts; bytewise fresh NPU gate still mandatory')
p.add_argument('--card',type=int,required=True);p.add_argument('--chip',type=int,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
if a.var_initial:
 a.short=True
 cases=[(4,16384,True,'g_ab_on',True,False),(8,16384,True,'old_base_off',True,False)]
elif a.trace:
 cases=[(8,672,False,'dgl_ab_off',True,False),(4,672,False,'dgl_ab_on',False,False),
        (8,16384,True,'old_base_off',False,False),(4,16384,True,'old_base_off',False,False)]
 if a.trace_native_only:cases=cases[:2]
 if a.trace_long:cases=[(h,131072,var,cfg,False,prefetch) for h,t,var,cfg,initial,prefetch in cases]
elif a.short:
 cases=[(8,32*n,False,'dgl_ab_off',initial,False) for n in (1,2,3,5,9,16,21) for initial in (False,True)]
 cases += [(4,32*n,False,cfg,False,False) for cfg in ('gl_base_on','dgl_ab_on') for n in (1,2,3,5,9,16,21)]
 cases += [(8,672,False,'old_base_off',True,False),(8,672,False,'dgl_ab_off',True,True)]
else:
 cases=[(*x,False,False) for x in CASES if not a.first_long or (x[0]==8 and x[1]==131072 and not x[2])]
if a.case_indices is not None and not(a.short or a.trace):cases=[x for i,x in enumerate(cases) if i in a.case_indices]
if a.trace_case_indices is not None:
 assert a.trace;cases=[x for i,x in enumerate(cases) if i in a.trace_case_indices]
if a.confirm:
 cases=[x for x in cases if (x[0]==4 and not (x[1]==131072 and x[2])) or (x[0]==8 and x[1]==16384 and x[2])]
def order(h,t,var,cfg):
 return 1 if cfg in ('g_ab_on','dgl_ab_on','dgl_ab_off') or (cfg=='old_base_off' and h==4) else 0
def key(h,t,var,cfg):return cfg+f'_o{order(h,t,var,cfg)}_s1_p{a.policy}'
def label(h,t,var,cfg,initial,no_prefetch):
 return f'h{h}-t{t}-'+('varlen' if var else 'dense')+f'-{cfg}'+('-init' if initial else '')+('-no-prefetch' if no_prefetch else '')
if a.worker:
 import check_chunk_kda_c32_g5_replay as harness
 for h,t,var,cfg,initial,no_prefetch in cases:
  plain=cfg.rsplit('_',1)[0];route=plain.rsplit('_',1)[0];partners={'gl':['l','gl'],'dgl':['dl','dgl']}.get(route,[route] if route!='old' else ['l'])
  name=label(h,t,var,cfg,initial,no_prefetch)
  cmd=['g4','--directory',str(a.old),'--full-bulk-directory',str(a.bulk),'--slot-directory',str(a.slots),
   '--bridge-directory',str(a.bridges),'--bridge-configs',*partners,'--prepare-route',route,
   '--operand-ready-directory',str(a.g4),'--operand-ready-config',cfg,'--g5-key',key(h,t,var,cfg),'--g4-candidate','--sync-base',
   '--heads',str(h),'--tokens',str(t),'--repeat','1' if a.short else '5','--result',str(a.output/(name+'.json'))]
  if plain.endswith('_ab'):cmd+=['--prepare-candidate-directory',str(a.selected)]
  if cfg.endswith('_on'):cmd+=['--g3-baseline-directory',str(a.accepted)]
  if order(h,t,var,cfg):cmd+=['--g4-baseline-directory',str(a.g4_baseline)]
  if cfg=='old_base_off' and a.slot_control and a.policy:cmd+=['--slot-control-directory',str(a.slot_control)]
  if a.source_control:cmd+=['--source-control-directory',str(a.source_control)]
  if a.trace:cmd+=['--g5-production-directory',str(a.production)]
  if var:cmd+=['--varlen']
  elif h==4:cmd+=['--quartet']
  if initial:cmd+=['--initial']
  if no_prefetch:cmd+=['--no-factor-prefetch']
  if a.trace:cmd+=['--g5-trace']
  if a.trace_off:cmd+=['--trace-off-directory',str(a.trace_off)]
  if a.score_dump:cmd+=['--score-dump-directory',str(a.score_dump),'--score-reference-directory',str(a.score_reference)]
  if a.reverse:cmd+=['--lag-reverse']
  if not a.short and not a.trace and not a.score_dump:cmd+=['--c64']
  if a.fp64_reference and h==8 and not var:
   cmd+=['--fp64-reference-dir',str(a.fp64_reference),'--mixed-case-file',str(a.case_file)]
  print('CASE_BEGIN',name,flush=True);sys.argv=cmd;harness.main();print('CASE_END',name,flush=True)
 raise SystemExit(0)
audit=json.loads((a.output/'processes.json').read_text()) if a.reuse_collection else collect([sys.executable,__file__,*sys.argv[1:],'--worker'],a.output,a.card,a.chip)
if a.short or a.score_dump:
 for h,t,var,cfg,initial,no_prefetch in cases:
  result=json.loads((a.output/(label(h,t,var,cfg,initial,no_prefetch)+'.json')).read_text())
  assert result['g4_output_state_bytewise'] and result['g4_full_stream_bytewise']
 (a.output/'summary.json').write_text(json.dumps(dict(rows=[],short_cases=len(cases) if a.short else 0,score_cases=len(cases) if a.score_dump else 0,trace_cases=0,precision_only=True)))
 raise SystemExit(0)
raw=[]
for path in (a.output/'all-cases').rglob('op_summary_*.csv'):raw+=list(csv.DictReader(path.open()))
caps=[i for i,x in enumerate(raw) if x['Op Name']=='chunk_kda_c32_replay_capture'];assert len(caps)==len(cases),(len(caps),len(cases))
def stats(rows):
 v=[float(x['Task Duration(us)']) for x in rows];assert len(v)==5
 return dict(samples_us=v,median_us=statistics.median(v),min_us=min(v),max_us=max(v))
report=[]
for ci,((h,t,var,cfg,initial,no_prefetch),cap) in enumerate(zip(cases,caps)):
 name=label(h,t,var,cfg,initial,no_prefetch);r=json.loads((a.output/(name+'.json')).read_text())
 assert r['g4_output_state_bytewise'] and r['g4_full_stream_bytewise']
 if a.short or a.trace:continue
 plain=cfg.rsplit('_',1)[0];route=plain.rsplit('_',1)[0];base='chunk_kda_c32_prepare_ab_'+route+'_full' if plain.endswith('_ab') else 'chunk_kda_c32_replay_full' if route=='old' else f'chunk_kda_c32_replay_full_bridge_{route}'
 end=[i for i in range(cap,len(raw)) if raw[i]['Op Name'].endswith('_ChunkKdaFwdFinalize_ChunkKdaFwdFinalize')][6]
 if cfg.endswith('_on'):base='chunk_kda_c32_g3_'+plain+'_full'
 if order(h,t,var,cfg):base='chunk_kda_c32_g4_'+cfg+'_full'
 tasks=raw[cap-1:end+1];old=[x for x in tasks if x['Op Name']==base]
 new=[x for x in tasks if x['Op Name']==f'chunk_kda_c32_g5_{key(h,t,var,cfg)}_full']
 assert (len(old),len(new))==((8,15) if a.reverse else (15,8))
 mapping={(x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in old+new};assert len(mapping)==1
 assert list(mapping)[0][1:]==(('20','40') if h==8 and var else ('16','32'))
 triple=tasks[-21:];assert all(triple[i]['Device_id']==r['physical_device_selector'] for i in range(21))
 groups=[]
 for kernel in ('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize'):
  group=[x for x in triple if x['Op Name'].endswith('_'+kernel+'_'+kernel)];assert len(group)==7
  groups.append([float(x['Task Duration(us)']) for x in group[2:7]])
 assert all(triple[i]['Op Name'].endswith('_'+('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize')[i%3]) for i in range(21))
 sums=[sum(x) for x in zip(*groups)]
 row=dict(case=name,config=cfg,g5_key=key(h,t,var,cfg),g4_order=order(h,t,var,cfg),G1=stats(old[3:8]),G4=stats(new[3:8]),
  bracket=stats((new if a.reverse else old)[10:15]),C64=dict(samples_us=sums,median_us=statistics.median(sums),min_us=min(sums),max_us=max(sums)),
  mapping=list(mapping)[0],loaded=r['loaded_objects'],external_or_unknown=interference(audit,r['timing_windows']))
 if cfg=='old_base_off' and a.slot_control and a.policy:
  c1=[x for x in tasks if x['Op Name']==f'chunk_kda_c32_g5_{key(h,t,var,cfg).rsplit("_p",1)[0]}_p0_full'];assert len(c1)==8
  row['C1']=stats(c1[3:8]);row['C1_over_C0']=row['C1']['median_us']/row['G1']['median_us'];row['C2_over_C1']=row['G4']['median_us']/row['C1']['median_us']
 for mode in ('ho','h'):
  base_mode='chunk_kda_c32_replay_'+mode if route=='old' else f'chunk_kda_c32_replay_{mode}_bridge_{route}'
  if cfg.endswith('_on'):base_mode='chunk_kda_c32_g3_'+plain+'_'+mode
  if order(h,t,var,cfg):base_mode='chunk_kda_c32_g4_'+cfg+'_'+mode
  group=[x for x in tasks if x['Op Name']==base_mode];ng=[x for x in tasks if x['Op Name']==f'chunk_kda_c32_g5_{key(h,t,var,cfg)}_{mode}']
  assert len(group)==len(ng)==8,(len(group),len(ng),name,mode)
  row['G1_'+mode]=stats(group[3:8]);row['G4_'+mode]=stats(ng[3:8])
  control_name=f'chunk_kda_c32_g5_{key(h,t,var,cfg).rsplit("_p",1)[0]}_p0_{mode}'
  control=[x for x in tasks if x['Op Name']==control_name]
  if cfg=='old_base_off' and a.slot_control and a.policy and control:
   assert len(control)==8;row['C1_'+mode]=stats(control[3:8])
 if a.source_control:
  ck=key(h,t,var,cfg).rsplit('_s',1)[0]+'_s0_p0'
  for mode in ('full','ho','h'):
   group=[x for x in tasks if x['Op Name']==f'chunk_kda_c32_g5_{ck}_{mode}'];assert len(group)==8
   row['source_'+mode]=stats(group[3:8])
 row['valid']=not row['external_or_unknown'];row['G4_over_G1']=row['G4']['median_us']/row['G1']['median_us'];row['C64_over_G4']=row['C64']['median_us']/row['G4']['median_us']
 if 'mixed_original_output' in r:
  row['fresh_precision']=r.get('prepare_precision',dict(output=r['fp64_output'],state=r['fp64_state'],mixed_output=r['mixed_original_output'],mixed_state_auxiliary=r['mixed_original_state_auxiliary']))
 if a.precision:
  previous=json.loads((a.precision/(f'h{h}-t{t}-'+('varlen' if var else 'dense')+'.json')).read_text())
  reference_key='full' if route=='old' else f'bridge_{route}_full'
  assert previous['loaded_objects'][reference_key]['sha256']==r['loaded_objects'][reference_key]['sha256']
  row['precision']=row.get('fresh_precision',dict(output=previous['fp64_output'],state=previous['fp64_state'],mixed_output=previous['mixed_original_output']) if route=='old' else previous['bridge_precision'][route])
  assert row['precision']['mixed_output']['result'] and row['precision']['output']['nonfinite']==row['precision']['state']['nonfinite']==0
 report.append(row)
(a.output/'summary.json').write_text(json.dumps(dict(rows=report,short_cases=len(cases) if a.short else 0,trace_cases=len(cases) if a.trace else 0),indent=2));print('G4_ROWS',[(r['case'],r['valid'],r['G4_over_G1']) for r in report],flush=True)
assert all(r['valid'] for r in report)
