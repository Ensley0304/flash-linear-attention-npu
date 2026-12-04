"""Slot generations, issue timestamps and locally observed completions.

Observed completion is an upper bound on hardware completion. Wait intervals
contain event/scalar overhead; none of these fields is a hardware busy sample.
"""
import json
from pathlib import Path
import struct
import sys
FIELDS={8:'D_mmad_issue',9:'Kres_load_issue',10:'E_load_issue',11:'E_mmad_issue',
    12:'Y_mmad_issue',13:'Y_fix_issue',14:'Delta_mmad_issue',15:'Delta_fix_issue',
    16:'O_mmad_issue',17:'O_fix_issue',18:'next_Kplus_load_issue',
    19:'D_M_complete_observed',20:'D_FIX_complete_observed',21:'Y_FIX_complete_observed',
    22:'Delta_M_complete_observed',23:'Delta_FIX_complete_observed',24:'O_FIX_complete_observed',
    25:'Kres_MTE1_complete_observed',26:'next_Kplus_MTE1_complete_observed',31:'state_ready_observed',
    32:'D_M_wait_begin',33:'D_FIX_wait_begin',34:'Y_FIX_wait_begin',35:'post_StateReady_MTE2_S_fence_begin',
    36:'Delta_M_wait_begin',37:'Delta_FIX_wait_begin',38:'O_bank0_FIX_wait_begin',39:'O_bank1_FIX_wait_begin'}
for name in sys.argv[1:]:
    path=Path(name);meta=json.loads(path.read_text());modes={}
    heads=meta['heads'];blocks=meta['blocks'];seqs=len(meta['cu'])-1
    sample_chunks=(8,9,10,11) if meta.get('fixed8_trace_schema',0)>=1 else (8,128,512,2048)
    for mode,filename in meta['slot_trace_files'].items():
        blob=(path.parent/Path(filename).name).read_bytes()
        assert len(blob)==seqs*heads*blocks*3*5*1024
        rows=[];seen=set()
        for ordinal in range(len(blob)//1024):
            v=[struct.unpack_from('<I',blob,ordinal*1024+(i//8)*128+(i%8)*4)[0] for i in range(64)]
            if v[0]!=0x534c4f54:continue
            sample=ordinal%5;coord=ordinal//5;lane=coord%3;coord//=3
            group=coord%blocks;coord//=blocks;head=coord%heads;seq=coord//heads
            assert lane==0 and group%2==1 and (seq,head,group)==(v[1],v[2],v[4])
            assert v[3]==sample_chunks[sample] and v[5]==v[3]%2 and v[63]==1
            key=(seq,head,group,lane,v[3]);assert key not in seen;seen.add(key)
            assert sorted(v[40:45])==[3,4,5,6,7],v[40:45]
            for ids in (v[45:50],v[50:55],v[55:60]):assert len(set(ids))==5 and max(ids)<8
            stamps={label:tick for index,label in FIELDS.items() if (tick:=v[index])!=0}
            def dt(end,start):return (v[end]-v[start])&0xffffffff
            waits={label:dt(end,start) for label,end,start in (
                ('D_M_observed_wait',19,32),('D_FIX_observed_wait',20,33),
                ('Y_FIX_observed_wait',21,34),('post_StateReady_MTE2_S_fence',31,35),
                ('Delta_M_observed_wait',22,36),('Delta_FIX_observed_wait',23,37))}
            rows.append(dict(seq=seq,head=head,logical_group=group,lane=lane,chunk=v[3],bank=v[5],
                output_chunk=v[27] if v[16] else None,output_bank=v[28] if v[16] else None,
                next_Kplus_chunk=v[29] if v[18] else None,columns=v[30]&0xfff,output=bool(v[30]&0x1000),
                absolute_local_ticks=stamps,observed_wait_ticks=waits,
                prior_output_issue_ticks=[v[6],v[7]] if v[6] else None,
                event_receipt=dict(a_and_state_free=v[40:45],input_ready=v[45:50],
                    c_free=v[50:55],result_ready=v[55:60],gm_ready=v[60],y_read=v[61],y_write=v[62])))
        expected=sum(sum(i<(end-start)//32 for i in sample_chunks)
            for start,end in zip(meta['cu'],meta['cu'][1:]))*heads*(2 if meta['quartet'] else 1)
        assert len(rows)==expected,(mode,len(rows),expected)
        modes[mode]=rows
    result=dict(source=str(path),modes=modes,scope='sparse scalar issue and completion-observation timestamps',
        warning='Not hardware busy or exact completion timestamps; fences perturb scheduling; no cross-core subtraction')
    path.with_suffix('.slots.decoded.json').write_text(json.dumps(result,indent=2)+'\n',newline='\n')
    print(path.name,{mode:len(rows) for mode,rows in modes.items()},flush=True)
