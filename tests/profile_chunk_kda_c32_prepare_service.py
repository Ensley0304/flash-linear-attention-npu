"""Fixed P8 S0/S1/S2 service observations; not a producer-throughput bound."""
import argparse,csv,json,statistics,sys
from pathlib import Path
from c32_profile_guard import collect,interference
p=argparse.ArgumentParser()
for name in ('old','bulk','slots','trace','production','output'):p.add_argument('--'+name,type=Path,required=True)
p.add_argument('--worker',action='store_true');p.add_argument('--card',type=int,required=True);p.add_argument('--chip',type=int,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
if a.worker:
 import check_chunk_kda_c32_replay as harness
 sys.argv=['fixed-p8-service','--directory',str(a.old),'--full-bulk-directory',str(a.bulk),'--slot-directory',str(a.slots),
   '--bridge-directory',str(a.trace),'--bridge-production',str(a.production),'--bridge-configs','dl','dgl',
   '--bridge-trace','--supply-trace','--prepare-service-trace','--sync-base','--heads','8','--tokens','131072',
   '--repeat','5','--result',str(a.output/'trace.json')]
 harness.main();raise SystemExit(0)
audit=collect([sys.executable,__file__,*sys.argv[1:],'--worker'],a.output,a.card,a.chip)
r=json.loads((a.output/'trace.json').read_text());assert r['bridge_trace_matches_production'] and r['prepare_service_trace_schema']==1
raw=[]
for path in (a.output/'all-cases').rglob('op_summary_*.csv'):raw+=list(csv.DictReader(path.open()))
tasks=[x for x in raw if x['Op Name']=='chunk_kda_c32_replay_full_bridge_dgl'];assert len(tasks)==23,len(tasks)
def stats(rows):
 v=[float(x['Task Duration(us)']) for x in rows];assert len(v)==5
 return dict(samples_us=v,median_us=statistics.median(v),min_us=min(v),max_us=max(v))
report=dict(production=stats(tasks[4:9]),trace=stats(tasks[11:16]),production_again=stats(tasks[18:23]),
 loaded=r['loaded_objects'],external_or_unknown=interference(audit,r['timing_windows']),
 warning='Sparse fences and dumps perturb stage elapsed; no cross-core subtraction,busy,or additive lower bound')
report['valid']=not report['external_or_unknown'];(a.output/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
assert report['valid']
