#!/usr/bin/env python3
"""Offline independent FFTS verification from downloaded original bytes."""
import argparse,csv,hashlib,json,sqlite3,struct
from pathlib import Path

def check(raw,blocks,contexts):
    byoffset={int(v['raw_byte_offset']):v for v in blocks+contexts}
    assert len(raw)==len(byoffset)*128 and len(byoffset)==len(blocks)+len(contexts)
    fmt=struct.Struct('<4HQ2HBBHLHH12Q');assert fmt.size==128
    fields=0
    for offset in range(0,len(raw),128):
        chunk=raw[offset:offset+128];row=byoffset[offset];tag=chunk[0]&63;assert tag in (40,41)
        x=fmt.unpack(chunk) if tag==41 else struct.unpack('<4HQ4HQ12Q',chunk)
        # Actual archived StreamExpandSpec is enabled, as independently checked below.
        stream=(x[3]&0x7fff) if x[2]&0x8000 else (x[2]&0x7fff)
        task=(x[3]&0x8000)|(x[2]&0x7fff) if x[2]&0x8000 else x[3]
        assert (stream,task)==(int(row['stream_id']),int(row['task_id']))
        if tag==41:
            actual=[x[7]&1,x[7]>>1,x[12],x[11],x[13],*x[15:23],*x[23:]]
            names=['core_type','physical_core_id','reported_block_id','reported_sub_block_id','total_cycle',*['pmu'+str(i) for i in range(8)],'raw_start','raw_end']
        else:
            actual=[x[10],*x[12:20],*x[20:]];names=['total_cycle',*['pmu'+str(i) for i in range(8)],'raw_start','raw_end']
        assert actual==[int(row[k]) for k in names],offset
        fields+=len(actual)+2
    return fields

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--path-map',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    paths=json.loads(a.path_map.read_text())
    prefix='role-pmu-task-block-v5b/'
    profile=prefix+'profile/all-cases/PROF_000001_20261206230432727_02955879HPILOCAP/'
    def get(key):return Path(paths[key])
    with sqlite3.connect('file:'+str(get(profile+'host/sqlite/stream_expand_spec.db'))+'?mode=ro',uri=True) as db:
        assert db.execute('select expand_status from StreamExpandSpec').fetchall()==[(1,)]
    raw=get(profile+'device_2/data/ffts_profile.data.2.slice_0').read_bytes()
    blocks=list(csv.DictReader(get(prefix+'per-block-decode-v2/per-block-raw.csv').open()))
    contexts=list(csv.DictReader(get(prefix+'per-block-decode-v2/context-raw.csv').open()))
    fields=check(raw,blocks,contexts)
    negatives=[]
    try:check(raw[:-128],blocks,contexts)
    except AssertionError:negatives.append('missing raw record rejected')
    broken=[dict(r) for r in blocks];broken[0]['physical_core_id']=str(int(broken[0]['physical_core_id'])+1)
    try:check(raw,broken,contexts)
    except AssertionError:negatives.append('altered physical core mapping rejected')
    assert len(negatives)==2
    converted=list(csv.DictReader(get(prefix+'role-summary-v1/per-physical-core.csv').open()))
    assert len(converted)==len(blocks)
    byoffset={int(r['raw_byte_offset']):r for r in blocks}
    for r in converted:
        b=byoffset[int(r['raw_byte_offset'])]
        assert int(r['physical_core_id'])==int(b['physical_core_id']) and int(r['logical_block'])==int(b['reported_block_id'])
        assert int(r['logical_subblock'])==int(b['reported_sub_block_id'])
        assert int(r['total_cycles'])==int(b['total_cycle'])
        if int(b['core_type'])==0:
            assert int(r['MAC_cycles'])==int(b['pmu0'])+int(b['pmu1'])
            assert int(r['FIX_cycles'])==int(b['pmu5'])
        else:assert int(r['Vec_cycles'])==int(b['pmu0'])
        assert int(r['Scalar_cycles'])==int(b['pmu2'])
        if r['stable_frequency_MHz']:
            assert abs(float(r['Scalar_busy_us'])-int(b['pmu2'])/float(r['stable_frequency_MHz']))<1e-8
    report=dict(verified=True,all_records=len(blocks)+len(contexts),block_records=len(blocks),context_records=len(contexts),
        compared_raw_scalar_fields=fields,converted_rows_verified=len(converted),negative_controls=negatives,
        independent_decoder='Python struct plus actual stream expansion protocol; all records, no event/row filtering',
        raw_sha256=hashlib.sha256(raw).hexdigest(),verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
