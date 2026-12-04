"""Sparse producer/consumer local completion observations, never busy time."""
import json, statistics, struct, sys
from pathlib import Path

PRODUCER={'FREE':(6,7),'gate':(8,9),'norm0':(10,11),'score0':(12,13),
          'projection0':(14,15),'norm1':(16,17),'score1':(18,19),
          'projection1':(20,21),'score_DMA':(23,24),'S2_issue':(24,25),
          'MA_retire':(25,26),'MA_publish':(26,27),'prepared_to_MA':(22,27)}
CONSUMER={'factor_wait':(0,21),'metadata_complete':(21,22),
          'D_wait_to_Ccorr':(4,5),'solve_acquire':(23,24),
          'Delta_wait_to_state_complete':(8,15),'Delta_arrived_to_state_complete':(16,15)}

def decode(path):
    meta=json.loads(path.read_text());assert meta['bridge_trace_matches_production']
    result={'warning':'local ticks, sparse completion fences and dumping perturb schedule; no cross-core subtraction','modes':{}}
    for mode,name in meta['supply_trace_files'].items():
        if not mode.startswith('bridge_'):continue
        rows=[]
        blob=(path.parent/Path(name).name).read_bytes()
        for offset in range(0,len(blob),1024):
            values=struct.unpack_from('<32I',blob,offset)
            if values[0]!=0x53555050 or not mode.endswith('_full'):continue
            row=dict(seq=values[1],head=values[2],chunk=values[3],group=values[4],lane=values[5])
            for key,(begin,end) in PRODUCER.items():row[key]=(values[end]-values[begin])&0xffffffff
            row['ticks']=list(values);rows.append(row)
        consumers=[];aic=[]
        blob=(path.parent/Path(meta['trace_files'][mode]).name).read_bytes()
        for offset in range(0,len(blob),1024):
            values=[struct.unpack_from('<I',blob,offset+(i//8)*128+(i%8)*4)[0] for i in range(32)]
            if values[0]!=0x52504c59 or offset//1024%5==4:continue
            coord=offset//1024//5;lane=coord%3;group=coord//3%meta['blocks']
            diff=lambda a,b:(values[4+b]-values[4+a])&0xffffffff
            row=dict(seq=values[1],head=values[2],chunk=values[3],group=group,lane=lane)
            if group%2==1 and lane:
                row.update({k:diff(*v) for k,v in CONSUMER.items()});consumers.append(row)
            elif group%2==0 and lane==0 and mode.endswith('_full'):
                row.update(S1_inputs_complete=diff(1,2),S1_score_retire=diff(2,3));aic.append(row)
        def summarize(rows,keys):return {k:dict(median=statistics.median(r[k] for r in rows),min=min(r[k] for r in rows),max=max(r[k] for r in rows)) for k in keys} if rows else {}
        result['modes'][mode]=dict(producer=summarize(rows,PRODUCER),consumer=summarize(consumers,CONSUMER),
            AIC=summarize(aic,('S1_inputs_complete','S1_score_retire')),producer_rows=rows,consumer_rows=consumers,AIC_rows=aic)
    path.with_suffix('.supply-summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    for mode,data in result['modes'].items():print(mode,{role:{k:v['median'] for k,v in data[role].items()} for role in ('producer','consumer','AIC')})

if __name__=='__main__':
    for name in sys.argv[1:]:decode(Path(name))
