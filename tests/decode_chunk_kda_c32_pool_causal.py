"""Validate all12P/both owners and8C/both lanes; local elapsed only."""
import json,statistics,struct,sys
from pathlib import Path
def sample(n,count):
    points=[8,23,128,143,512,527,max(0,count-2),count-1]
    return points.index(n) if n in points else 8
def decode(path):
    meta=json.loads(path.read_text());assert meta['pool_schedule_bytewise'] and meta['pool_trace_bytes']==20*3*8*1024
    result={'warning':'sparse observed completion upper bounds, added fences and branches; no busy/summed critical path/cross-core subtraction','modes':{}}
    N=meta['tokens']//32
    for mode,name in meta['pool_causal_trace_files'].items():
        blob=(path.parent/Path(name).name).read_bytes();assert len(blob)==20*3*8*1024
        records={'P_AIV':[],'P_AIC':[],'C_AIV':[],'C_AIC':[]}
        seen=set()
        for record in range(20*3*8):
            offset=record*1024;magic=struct.unpack_from('<I',blob,offset)[0]
            if not magic:continue
            frame=record%8;slot=record//8;lane=slot%3;group=slot//3
            if magic==0x53555051:
                v=list(struct.unpack_from('<32I',blob,offset));n,count=v[28:30];head,chunk=v[2:4]
                assert group<12 and lane==v[5]+1 and group==v[4] and lane-1==(n&1)
                assert (head,chunk)==((group+12*n)%8,(group+12*n)//8)
                assert count==(8*N+11-group)//12 and sample(n,count)==frame
                diff=lambda a,b:(v[b]-v[a])&0xffffffff
                row=dict(group=group,lane=lane-1,n=n,head=head,chunk=chunk,
                    FREE=diff(6,7),gate=diff(8,9),norm0=diff(10,11),score0=diff(12,13),projection0=diff(14,15),
                    norm1=diff(16,17),score1=diff(18,19),projection1=diff(20,21),score_publish=diff(19,30),
                    score_wait_observed=diff(31,1),score_GM_UB=diff(23,24),S2_vector_complete=diff(24,25),
                    MA_GM_complete=diff(25,26),MA_publish=diff(26,27),ticks=v)
                kind='P_AIV'
            else:
                assert magic==0x504f4f4c,hex(magic)
                v=[struct.unpack_from('<I',blob,offset+(i//8)*128+(i%8)*4)[0] for i in range(48)]
                _,g,l,n,head,chunk,role,count=v[:8]
                assert (group,lane)==(g,l) and sample(n,count)==frame
                d=lambda a,b:(v[8+b]-v[8+a])&0xffffffff
                row=dict(group=group,lane=lane,n=n,head=head,chunk=chunk,ticks=v)
                if role==0:
                    assert group<12 and lane==0 and (head,chunk)==((group+12*n)%8,(group+12*n)//8)
                    kind='P_AIC';row.update(score_ready_wait=d(1,2),GM_L1=d(3,4),KK_M=d(5,6),KK_FIX=d(6,7),QK_M=d(8,9),QK_FIX=d(9,10),S1_total=d(2,11))
                elif lane:
                    assert group==12+head and n==chunk and count==N
                    kind='C_AIV';row.update(factor_wait=d(1,2),metadata=d(2,3),D_wait_and_DMA=d(4,5),D_to_Ccorr=d(4,7),
                        Ccorr_vector_to_GM=d(6,7),solve_wait=d(8,9),corr_to_VecReady1=d(7,10),
                        Delta_wait_and_DMA=d(14,16),gamma_observe_after_Delta=d(16,13),state_vector=d(17,18),state_GM=d(19,20),
                        Delta_arrived_to_state_complete=d(16,20),state_publish=d(20,21))
                else:
                    assert group==12+head and n==chunk and count==N
                    kind='C_AIC';row.update(factor_rendezvous=d(1,2),state_factor_GM_L1=d(3,4),corr_solve_rendezvous=d(13,14),MA_corr_GM_L1=d(14,15),
                        Y_M_observed=d(16,17),Y_FIX_observed=d(17,18),Delta_M_observed=d(19,20),Delta_FIX_observed=d(20,21),
                        next_factor_wait=d(24,25),state_wait=d(26,27))
                    if mode!='pool12_h':row.update(output_chunk=v[8+29],output_bank=v[8+30],output_issue_local=v[8+22],output_fix0_local=v[8+23],output_fix1_local=v[8+31])
            key=(kind,group,lane,n);assert key not in seen;seen.add(key);records[kind].append(row)
        replay=mode in ('pool12_h','pool12_ho')
        expected_c=sum(sample(c,N)<8 for c in range(N))*8
        assert len(records['C_AIC'])==expected_c and len(records['C_AIV'])==2*expected_c
        expected_p=sum(sum(sample(n,(8*N+11-g)//12)<8 for n in range((8*N+11-g)//12)) for g in range(12))
        assert len(records['P_AIC'])==len(records['P_AIV'])==(0 if replay else expected_p)
        if not replay and N>=512:
            assert {(r['group'],r['lane']) for r in records['P_AIV']}=={(g,l) for g in range(12) for l in (0,1)}
        summary={}
        for kind,rows in records.items():
            keys=set(rows[0])-{'group','lane','n','head','chunk','ticks','output_chunk','output_bank','output_issue_local','output_fix0_local','output_fix1_local'} if rows else []
            summary[kind]={key:dict(median=statistics.median(r[key] for r in rows),min=min(r[key] for r in rows),max=max(r[key] for r in rows)) for key in keys}
        result['modes'][mode]=dict(summary=summary,records=records)
    path.with_suffix('.causal-summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(path.name,{m:{k:{x:y['median'] for x,y in v.items()} for k,v in d['summary'].items()} for m,d in result['modes'].items()})
if __name__=='__main__':
    for name in sys.argv[1:]:decode(Path(name))
