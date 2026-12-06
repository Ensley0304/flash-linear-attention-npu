#!/usr/bin/env python3
"""Preserve per-block hardware PMU records using the installed CANN decoder."""
import argparse,collections,csv,hashlib,json,sys
from pathlib import Path

SDK=Path('/usr/local/Ascend/cann-9.3.0.P009/tools/profiler/profiler_tool/analysis')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    sys.path.insert(0,str(SDK))
    from profiling_bean.stars.ffts_pmu import FftsPmuBean
    from profiling_bean.stars.ffts_block_pmu import FftsBlockPmuBean
    from msparser.compact_info.stream_expand_spec_reader import StreamExpandSpecReader
    stream_specs=list(a.profile.rglob('host/sqlite/stream_expand_spec.db'));assert len(stream_specs)==1
    StreamExpandSpecReader().load_stream_expand_spec(str(stream_specs[0].parent.parent))
    paths=sorted(a.profile.rglob('ffts_profile.data.*.slice_*'))
    paths=[q for q in paths if not q.name.endswith('.done')];assert paths
    csvs=list(a.profile.rglob('op_summary_*.csv'));assert len(csvs)==1
    with csvs[0].open(encoding='utf-8-sig',newline='') as f:ops=list(csv.DictReader(f))
    bykey={(int(r['Stream ID']),int(r['Task ID'])):r for r in ops};assert len(bykey)==len(ops)
    blocks=[];contexts=[];tags=collections.Counter()
    for path in paths:
        raw=path.read_bytes();assert len(raw)%128==0
        for offset in range(0,len(raw),128):
            chunk=raw[offset:offset+128];tag=chunk[0]&63;tags[tag]+=1;assert tag in (40,41)
            bean=(FftsBlockPmuBean if tag==41 else FftsPmuBean).decode(chunk)
            key=(bean.stream_id,bean.task_id);assert key in bykey,key
            op=bykey[key]
            row=dict(raw_file=str(path),raw_byte_offset=offset,stream_id=bean.stream_id,task_id=bean.task_id,
                subtask_id=bean.subtask_id,ffts_type=bean.ffts_type,subtask_type=bean.subtask_type,
                op_name=op['Op Name'],op_type=op['OP Type'],block_num=op['Block Num'],mix_block_num=op['Mix Block Num'],
                total_cycle=bean.total_cycle,raw_start=bean.time_list[0],raw_end=bean.time_list[1])
            row.update({'pmu'+str(i):v for i,v in enumerate(bean.pmu_list)})
            if tag==41:
                row.update(core_type=bean.core_type,physical_core_id=bean.core_id,
                    reported_block_id=bean.block_id,reported_sub_block_id=bean.sub_block_id)
                blocks.append(row)
            else:contexts.append(row)
    for name,rows in [('per-block-raw.csv',blocks),('context-raw.csv',contexts)]:
        assert rows
        with (a.output/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    grouped=collections.defaultdict(list)
    for row in blocks:grouped[(row['stream_id'],row['task_id'])].append(row)
    tasks=[]
    for key,op in bykey.items():
        rows=grouped[key];assert rows
        pertype={}
        for core_type in (0,1):
            picked=[r for r in rows if r['core_type']==core_type]
            pertype[str(core_type)]=dict(count=len(picked),physical_core_ids=sorted({r['physical_core_id'] for r in picked}),
                reported_block_ids=sorted({r['reported_block_id'] for r in picked}),
                reported_sub_block_ids=sorted({r['reported_sub_block_id'] for r in picked}))
        tasks.append(dict(stream_id=key[0],task_id=key[1],op_name=op['Op Name'],per_core_type=pertype))
    sources=['profiling_bean/stars/ffts_pmu.py','profiling_bean/stars/ffts_block_pmu.py',
        'profiling_bean/stars/stars_common.py','profiling_bean/struct_info/struct_decoder.py',
        'msparser/data_struct_size_constant.py','mscalculate/stars/ffts_pmu_calculator.py']
    report=dict(raw_files={str(q):sha(q) for q in paths},op_summary=str(csvs[0]),op_summary_sha256=sha(csvs[0]),
        SDK_sources={str(SDK/q):sha(SDK/q) for q in sources},tags=dict(tags),task_count=len(ops),
        context_records=len(contexts),block_records=len(blocks),tasks=tasks,
        stream_expand_db=str(stream_specs[0]),stream_expand_db_sha256=sha(stream_specs[0]),
        stream_expand=StreamExpandSpecReader().is_stream_expand,
        scope='actual per-block records, no aggregate replication; raw cycles only, frequency conversion pending')
    (a.output/'decode-proof.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('tags','task_count','context_records','block_records')}),flush=True)
if __name__=='__main__':main()
