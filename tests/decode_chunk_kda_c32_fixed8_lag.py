"""Whole-kernel consecutive four-chunk issue/order + local completed bridges."""
import json
import statistics
import struct
import sys
from pathlib import Path

for name in sys.argv[1:]:
    path=Path(name);meta=json.loads(path.read_text());assert meta['fixed8_trace_schema'] in (1,2)
    slots=json.loads(path.with_suffix('.slots.decoded.json').read_text())['modes']
    summary={};records={}
    for mode,filename in meta['trace_files'].items():
        blob=(path.parent/Path(filename).name).read_bytes();rows=[]
        for ordinal in range(len(blob)//1024):
            v=[struct.unpack_from('<I',blob,ordinal*1024+(i//8)*128+(i%8)*4)[0] for i in range(32)]
            if v[0]!=0x52504c59:continue
            sample=ordinal%5;coord=ordinal//5;lane=coord%3;coord//=3;group=coord%meta['blocks'];coord//=meta['blocks'];head=coord%8
            if sample>=4 or group%2==0:continue
            assert head==v[2] and group==2*head+1 and v[3]==8+sample
            tick=lambda field:v[4+field]
            dt=lambda start,end:(tick(end)-tick(start))&0xffffffff
            row=dict(head=head,group=group,lane=lane,chunk=v[3])
            if lane==0:
                slot=next(x for x in slots[mode] if (x['head'],x['chunk'])==(head,v[3]))
                stamps=slot['absolute_local_ticks'];output=slot['output']
                if output:
                    expected=v[3]-1 if '_lag' in mode else v[3]
                    assert slot['output_chunk']==expected and slot['output_bank']==expected%2
                    order=(stamps['Y_mmad_issue']-stamps['O_mmad_issue'])&0xffffffff
                    signed=order if order<2**31 else order-2**32
                    assert (signed>0)==('_lag' in mode),(mode,row,signed)
                    row['O_issue_to_Y_issue_signed_ticks']=signed
                    row['output_chunk']=expected;row['output_bank']=expected%2
                if meta['fixed8_trace_schema']>=2:
                    row['VecReady1_wait_issue_to_complete_observed_ticks']=dt(19,20)
                # v1 mark6 precedes added D observation in lag; its region
                # is neither an equivalent wait boundary nor hardware busy.
                row['nextfactor_issue_to_StateReady_complete_observed_ticks']=(stamps['state_ready_observed']-tick(12))&0xffffffff
            else:
                assert tick(15) and tick(5)
                row['D_wait_issue_to_Ccorr_complete_ticks']=dt(4,5)
                row['Delta_wait_issue_to_state_MTE3_complete_ticks']=dt(8,15)
            rows.append(row)
        assert len(rows)==8*4*3,(mode,len(rows))
        records[mode]=rows
        keys=set().union(*(set(x) for x in rows))-{'head','group','lane','chunk','output_chunk','output_bank'}
        summary[mode]={k:statistics.median(x[k] for x in rows if k in x) for k in sorted(keys)}
    output=dict(summary=summary,records=records,
        scope='8 heads,each consumer AIC and both AIV,consecutive chunks8..11; output/state bytewise',
        warning='Local elapsed/issue/completion-observed upper bounds with fences. No cross-core subtraction,busy or sum of overlapping regions.')
    path.with_suffix('.fixed8-causal.decoded.json').write_text(json.dumps(output,indent=2))
    print(path.name,json.dumps(summary))
