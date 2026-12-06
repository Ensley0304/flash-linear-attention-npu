#!/usr/bin/env python3
"""Read CPU torch ZIP storage bytes without importing torch or executing pickle."""
import argparse,collections,hashlib,io,itertools,json,math,pickle,zipfile
from pathlib import Path

SIZES={'BFloat16Storage':2,'HalfStorage':2,'FloatStorage':4,'DoubleStorage':8,'LongStorage':8,'IntStorage':4,'ShortStorage':2,'ByteStorage':1,'BoolStorage':1}
def rebuild(storage,offset,size,stride,*unused):
    return dict(_tensor=True,storage=storage,offset=offset,size=list(size),stride=list(stride))
class Reader(pickle.Unpickler):
    def find_class(self,module,name):
        if module=='torch._utils' and name in ('_rebuild_tensor_v2','_rebuild_tensor'):return rebuild
        if module=='torch' and name in SIZES:return name
        if module=='collections' and name=='OrderedDict':return collections.OrderedDict
        raise ValueError(('pickle global not permitted',module,name))
    def persistent_load(self,pid):
        assert isinstance(pid,tuple) and len(pid)==5 and pid[0]=='storage' and pid[1] in SIZES and pid[3]=='cpu',pid
        return dict(dtype=pid[1],key=pid[2],location=pid[3],numel=pid[4],element_bytes=SIZES[pid[1]])
def digest_file(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
    return h.hexdigest()
def tensors(v,prefix=''):
    if isinstance(v,dict):
        if v.get('_tensor'):yield prefix,v
        else:
            for k,x in v.items():yield from tensors(x,prefix+'.'+str(k) if prefix else str(k))
    elif isinstance(v,(tuple,list)):
        for k,x in enumerate(v):yield from tensors(x,prefix+'.'+str(k))
def inspect(path):
    path=Path(path);records=[];storage={}
    with zipfile.ZipFile(path) as z:
        pk=[n for n in z.namelist() if n.endswith('/data.pkl')];assert len(pk)==1
        base=pk[0][:-len('data.pkl')];obj=Reader(io.BytesIO(z.read(pk[0]))).load()
        for name,t in tensors(obj):
            s=t['storage'];member=base+'data/'+s['key'];nbytes=s['numel']*s['element_bytes'];assert z.getinfo(member).file_size==nbytes
            if member not in storage:
                h=hashlib.sha256()
                with z.open(member) as f:
                    for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
                storage[member]=dict(bytes=nbytes,sha256=h.hexdigest(),zip_crc32=z.getinfo(member).CRC)
            numel=math.prod(t['size']);stride=1;contiguous=True
            for dim,step in zip(reversed(t['size']),reversed(t['stride'])):
                if dim>1 and step!=stride:contiguous=False
                stride*=dim
            byte_offset=t['offset']*s['element_bytes'];logical_bytes=numel*s['element_bytes']
            if contiguous and byte_offset==0 and logical_bytes==nbytes:logical_sha=storage[member]['sha256']
            else:
                h=hashlib.sha256()
                if contiguous:
                    with z.open(member) as f:
                        f.seek(byte_offset);remaining=logical_bytes
                        while remaining:
                            b=f.read(min(remaining,16*1024*1024));assert b;h.update(b);remaining-=len(b)
                else:
                    raw=z.read(member);width=s['element_bytes']
                    if t['stride'][-1]==1:
                        for idx in itertools.product(*(range(d) for d in t['size'][:-1])):
                            at=(t['offset']+sum(i*j for i,j in zip(idx,t['stride'][:-1])))*width
                            h.update(raw[at:at+t['size'][-1]*width])
                    else:
                        for idx in itertools.product(*(range(d) for d in t['size'])):
                            at=(t['offset']+sum(i*j for i,j in zip(idx,t['stride'])))*width;h.update(raw[at:at+width])
                    del raw
                logical_sha=h.hexdigest()
            records.append(dict(key=name,dtype=s['dtype'],shape=t['size'],stride=t['stride'],storage_offset=t['offset'],storage_member=member,
                storage_bytes=nbytes,storage_sha256=storage[member]['sha256'],logical_bytes=logical_bytes,logical_sha256=logical_sha,contiguous=contiguous))
    return dict(path=str(path),file_bytes=path.stat().st_size,file_sha256=digest_file(path),data_pickle_member=pk[0],storages=storage,tensors=records)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--main-manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    main=json.loads(a.main_manifest.read_text());containers=main['actual_tensor_containers'];unique={};cases=[]
    for c in containers:
        actual=inspect(c['path']);assert actual['file_sha256']==c['sha256']
        bykey={t['key']:t for t in actual['tensors']}
        assert all(bykey[k]['logical_sha256']==v for k,v in c['storage_sha256'].items())
        # Input banks and accepted original goldens may be shared between CU
        # variants. Read each distinct existing container once; do not copy it.
        for key in ('input_bank','original_golden'):
            f=c[key]
            if f not in unique:unique[f]=inspect(f)
        golden=unique[c['original_golden']];assert golden['file_sha256']==c['original_golden_sha256']
        inputs=unique[c['input_bank']];input_rows={t['key']:t for t in inputs['tensors']}
        for i,n in enumerate(('q','k','v','g','beta','alog','dt')):assert input_rows['raw_inputs.'+str(i)]['logical_sha256']==c['input_sha256'][n]
        cases.append(dict(case=c['case'],actual=actual,input_bank=c['input_bank'],original_golden=c['original_golden']))
        print('INDEXED_ACTUAL_STORAGE',c['case'],len(actual['tensors']),flush=True)
    report=dict(cases=cases,reused_containers=unique,count=len(cases),all_actual_logical_storage_sha_verified=True,
        no_torch_import=True,restricted_pickle_globals=True,NPU_context=False,unique_input_golden_containers=len(unique),
        indexer_sha256=digest_file(Path(__file__)),main_manifest_sha256=digest_file(a.main_manifest))
    a.output.write_text(json.dumps(report,indent=2)+'\n');print('TENSOR_STORAGE_INDEX_COMPLETE',len(cases),len(unique),flush=True)
if __name__=='__main__':main()
