"""A+B all eight frozen mappings; optional reverse/lag phases in one context."""
import argparse,csv,hashlib,json,os,runpy,statistics,sys
from pathlib import Path
from c32_profile_guard import collect,interference
CASES=((4,16384,False,'gl'),(4,16384,True,'g'),(4,131072,False,'dgl'),(4,131072,True,'old'),
       (8,16384,False,'dgl'),(8,16384,True,'l'),(8,131072,False,'dgl'),(8,131072,True,'old'))
p=argparse.ArgumentParser()
for name in ('old','bulk','slots','bridges','selected','batch','output','precision','reference','case_file'):
 p.add_argument('--'+name.replace('_','-'),type=Path,required=True)
p.add_argument('--worker',action='store_true');p.add_argument('--short',action='store_true')
p.add_argument('--reverse-fixed',action='store_true');p.add_argument('--lag-stack',action='store_true')
p.add_argument('--fp64-h8',action='store_true');p.add_argument('--reverse-models',action='store_true')
p.add_argument('--preflight',action='store_true',help='same-context dense stream gate before formal phases')
p.add_argument('--models',choices=['all','h4','h8'],default='all')
p.add_argument('--pool-reference',type=Path,help='frozen P12 only for separate best-selection table')
p.add_argument('--reverse-fixed-configs',nargs='+',default=['old','a','b','ab'])
p.add_argument('--reverse-fixed-tokens',type=int,nargs='+',default=[131072,16384])
p.add_argument('--parse-only',action='store_true',help='reuse complete rows from an interrupted session; no device work')
p.add_argument('--card',type=int,required=True);p.add_argument('--chip',type=int,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
CASES=tuple(x for x in CASES if a.models=='all' or x[0]==int(a.models[1:]))
def command(h,t,var,route,result):
 partners={'gl':['l','gl'],'dgl':['dl','dgl']}.get(route,[route] if route!='old' else ['l'])
 cmd=['model-batch','--directory',str(a.old),'--full-bulk-directory',str(a.bulk),'--slot-directory',str(a.slots),
      '--bridge-directory',str(a.bridges),'--bridge-configs',*partners,'--prepare-candidate-directory',str(a.selected),
      '--prepare-route',route,'--prepare-model-compare','--sync-base','--heads',str(h),'--tokens',str(t),
      '--repeat','1' if a.short else '5','--result',str(result)]
 if var:cmd+=['--varlen']
 elif h==4:cmd+=['--quartet']
 if not a.short:cmd+=['--c64']
 if a.reverse_models:cmd+=['--lag-reverse']
 if a.pool_reference and h==8 and not var:
  cmd+=['--pool-directory',str(a.pool_reference),'--prepare-best-reference']
 return cmd
if a.worker:
 import check_chunk_kda_c32_replay as harness
 if a.preflight:
  (a.output/'preflight').mkdir(exist_ok=True)
  saved=a.short;a.short=True
  for h,t,var,route in ((4,256,False,'gl'),(4,256,False,'dgl'),(8,256,False,'dgl')):
   label=f'h{h}-t{t}-{route}'
   sys.argv=command(h,t,var,route,a.output/'preflight'/(label+'.json'))
   print('PREFLIGHT_BEGIN',label,flush=True);harness.main();print('PREFLIGHT_END',label,flush=True)
  a.short=saved
 if a.reverse_fixed:
  sys.argv=['reverse','--old',str(a.old),'--bulk',str(a.bulk),'--slots',str(a.slots),'--bridges',str(a.bridges),
   '--batch',str(a.batch),'--output',str(a.output/'reverse-fixed'),'--worker','--reverse','--card',str(a.card),'--chip',str(a.chip)]
  sys.argv+=['--configs',*a.reverse_fixed_configs,'--tokens',*map(str,a.reverse_fixed_tokens)]
  try:runpy.run_path('tests/profile_chunk_kda_c32_prepare_batch.py',run_name='__main__')
  except SystemExit as e:assert not e.code
 cases=CASES if not a.short else [(4,256,False,'gl'),(4,256,False,'dgl'),(8,256,False,'dgl')]
 for h,t,var,route in cases:
  label=f'h{h}-t{t}-'+('varlen' if var else 'dense')
  if a.short:label+='-'+route
  sys.argv=command(h,t,var,route,a.output/(label+'.json'))
  if not a.short and a.fp64_h8 and h==8 and not var:
   sys.argv+=['--fp64-reference-dir',str(a.reference),'--mixed-case-file',str(a.case_file)]
  print('MODEL_BEGIN',label,flush=True);harness.main();print('MODEL_END',label,flush=True)
 if a.lag_stack:
  for t in (131072,16384):
   sys.argv=['lag-stack','--directory',str(a.old),'--full-bulk-directory',str(a.bulk),'--slot-directory',str(a.slots),
    '--bridge-directory',str(a.bridges),'--bridge-configs','dl','dgl','--fixed8-directory',str(a.batch/'ab'),
    '--fixed8-compare','--pool-poison-check','--sync-base','--heads','8','--tokens',str(t),'--repeat','5',
    '--result',str(a.output/(f'lag-t{t}.json'))]
   harness.main()
 raise SystemExit(0)
assert not a.short
audit=(json.loads((a.output/'processes.json').read_text()) if a.parse_only else
       collect([sys.executable,__file__,*sys.argv[1:],'--worker'],a.output,a.card,a.chip))
raw=[]
for path in (a.output/'all-cases').rglob('op_summary_*.csv'):raw+=list(csv.DictReader(path.open()))
captures=[i for i,x in enumerate(raw) if x['Op Name']=='chunk_kda_c32_replay_capture']
preflight=3 if a.preflight else 0
reverse_count=len(a.reverse_fixed_tokens)*len(a.reverse_fixed_configs) if a.reverse_fixed else 0
skip=preflight+reverse_count
expected_captures=skip+len(CASES)+(2 if a.lag_stack else 0)
assert (len(captures)>=expected_captures if a.parse_only else len(captures)==expected_captures),len(captures)
def stats(rows):
 v=[float(x['Task Duration(us)']) for x in rows];assert len(v)==5
 return dict(samples_us=v,median_us=statistics.median(v),min_us=min(v),max_us=max(v))
result_rows=[]
for (h,t,var,route),capture in zip(CASES,captures[skip:skip+len(CASES)]):
 label=f'h{h}-t{t}-'+('varlen' if var else 'dense');r=json.loads((a.output/(label+'.json')).read_text())
 assert r['prepare_output_state_bytewise'] and r['prepare_full_stream_bytewise'] and r['prepare_stream_records']==h*t//32
 baseline='chunk_kda_c32_replay_full' if route=='old' else f'chunk_kda_c32_replay_full_bridge_{route}'
 final=[i for i in range(capture,len(raw)) if raw[i]['Op Name'].endswith('_ChunkKdaFwdFinalize_ChunkKdaFwdFinalize')][6]
 tasks=raw[capture-1:final+1]
 old=[x for x in tasks if x['Op Name']==baseline];new=[x for x in tasks if x['Op Name']==f'chunk_kda_c32_prepare_ab_{route}_full']
 assert (len(old),len(new))==((8,15) if a.reverse_models else (15,8)),(label,len(old),len(new))
 mapping={(x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in old+new};assert len(mapping)==1
 assert list(mapping)[0][1:]==(('20','40') if h==8 and var else ('16','32'))
 c64=[]
 for name in ('ChunkKdaFwdPrepare','ChunkFwdH','ChunkKdaFwdFinalize'):
  group=[x for x in tasks[-21:] if x['Op Name'].endswith('_'+name+'_'+name)];assert len(group)==7
  c64.append([float(x['Task Duration(us)']) for x in group[2:7]])
 sums=[sum(x) for x in zip(*c64)]
 receipt=json.loads((a.precision/(label+'.json')).read_text())
 key='full' if route=='old' else f'bridge_{route}_full'
 assert receipt['loaded_objects'][key]['sha256']==r['loaded_objects'][key]['sha256']
 precision=(dict(output=receipt['fp64_output'],state=receipt['fp64_state'],mixed_output=receipt['mixed_original_output'])
            if route=='old' else receipt['bridge_precision'][route])
 if a.fp64_h8 and h==8 and not var:precision=r['prepare_precision']
 assert precision['mixed_output']['result'] and precision['output']['nonfinite']==precision['state']['nonfinite']==0
 row=dict(case=label,route=route,old=stats(old[3:8]),candidate=stats(new[3:8]),mapping=list(mapping)[0],
  c64_full=dict(samples_us=sums,median_us=statistics.median(sums),min_us=min(sums),max_us=max(sums)),
  precision=precision,fresh_fp64=bool(a.fp64_h8 and h==8 and not var),full_stream_bytewise=True,
  loaded_objects=r['loaded_objects'],external_or_unknown=interference(audit,r['timing_windows']))
 row['valid']=not row['external_or_unknown'];row['candidate_over_old']=row['candidate']['median_us']/row['old']['median_us']
 row['c64_over_candidate']=row['c64_full']['median_us']/row['candidate']['median_us']
 row['candidate_again' if a.reverse_models else 'old_again']=stats(new[10:15] if a.reverse_models else old[10:15])
 row.update(MIX=int(row['mapping'][1]),P=int(row['mapping'][1])//2,C=int(row['mapping'][1])//2,
  consumer_V=64 if h==4 and not var else 128,longest_chunks=(t//32 if not var else (t//32*5//8 if h==4 else t//32*7//8)))
 if a.pool_reference and h==8 and not var:
  pool=[x for x in tasks if x['Op Name']=='chunk_kda_c32_pool12'];assert len(pool)==8
  assert {(x['Device_id'],x['Block Num'],x['Mix Block Num']) for x in pool}=={(os.environ['ASCEND_RT_VISIBLE_DEVICES'],'20','40')}
  row['frozen_P12_reference']=stats(pool[3:8]);row['P12_MIX']=20
 result_rows.append(row)
report=dict(rows=result_rows,scope='fixed mappings; P12 remains a separate frozen best-selection baseline',
            model_subset=a.models,unparsed_capture_markers=len(captures)-expected_captures,parse_only=a.parse_only)
if a.reverse_fixed:
 reverse=[]
 for (t,cfg),capture in zip([(t,cfg) for t in a.reverse_fixed_tokens for cfg in reversed(a.reverse_fixed_configs)],captures[preflight:skip]):
  index=captures.index(capture);tasks=raw[capture:captures[index+1]]
  r=json.loads((a.output/'reverse-fixed'/f't{t}-zero-{cfg}.json').read_text())
  old=[x for x in tasks if x['Op Name']=='chunk_kda_c32_replay_full_bridge_dgl']
  new=[x for x in tasks if x['Op Name']=='chunk_kda_c32_fixed8_full'];assert len(old)==8 and len(new)==15
  bad=interference(audit,r['timing_windows'])
  reverse.append(dict(tokens=t,config=cfg,old=stats(old[3:8]),candidate=stats(new[3:8]),candidate_again=stats(new[10:15]),
    valid=not bad,external_or_unknown=bad,loaded=r['loaded_objects']))
 report['reverse_fixed']=reverse
if a.lag_stack:
 stack=[]
 for t,capture in zip((131072,16384),captures[-2:]):
  index=captures.index(capture);tasks=raw[capture:captures[index+1] if index+1<len(captures) else len(raw)]
  r=json.loads((a.output/f'lag-t{t}.json').read_text());plain=[x for x in tasks if x['Op Name']=='chunk_kda_c32_fixed8_full']
  lag=[x for x in tasks if x['Op Name']=='chunk_kda_c32_fixed8_lag'];assert len(plain)==15 and len(lag)==8
  bad=interference(audit,r['timing_windows'])
  stack.append(dict(tokens=t,AB=stats(plain[3:8]),AB_again=stats(plain[10:15]),AB_lag=stats(lag[3:8]),
    lag_over_AB=statistics.median(float(x['Task Duration(us)']) for x in lag[3:8])/statistics.median(float(x['Task Duration(us)']) for x in plain[3:8]),
    valid=not bad,external_or_unknown=bad,loaded=r['loaded_objects']))
 report['lag_stack']=stack
(a.output/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
assert all(x['valid'] for x in result_rows+report.get('reverse_fixed',[])+report.get('lag_stack',[])),'interfered rows retained invalid'
