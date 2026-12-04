"""Finite actor protocol model: two AIV lanes/AIC per P, eight state chains.

Models blocking order and record generations, not hardware timing or memory
ordering. Device checks still mandatory. FREE is never manufactured early.
"""
import json

def check(producers,chunks):
    ready=set();scores=set();factor=set();solve=set();free={};writers={};done=[]
    def job(p,n):
        f=p+producers*n;return f%8,f//8
    def vector(p,lane):
        jobs=(8*chunks+producers-1-p)//producers
        for n in range(jobs):
            owner=lane==(n&1)
            if n==0 and not owner:yield ('noop',p,n)
            if n==0 and owner:yield ('prepare',p,n)
            if owner and n+1<jobs:yield ('noop',p,n+1)
            if not owner and n+1<jobs:yield ('prepare',p,n+1)
            yield ('score_wait',p,n)
            if owner:yield ('solve',p,n)
    def cube(p):
        for n in range((8*chunks+producers-1-p)//producers):yield ('score',p,n)
    def consumer(h):
        for c in range(chunks):yield ('consume',h,c)
    actors=[iter(vector(p,l)) for p in range(producers) for l in range(2)]+[iter(cube(p)) for p in range(producers)]+[iter(consumer(h)) for h in range(8)]
    pending=[next(a,None) for a in actors];steps=0
    while any(pending):
        progress=False
        for i,event in enumerate(pending):
            if event is None:continue
            op,a,b=event;ok=False
            if op=='noop':ready.add((a,b,'noop'));ok=True
            elif op=='prepare':
                h,c=job(a,b);s=c%4
                if c<4 or free.get((h,s),0)>=c//4:
                    assert (h,c) not in writers
                    writers[h,c]=a;factor.add((h,c));ready.add((a,b,'prepare'));ok=True
            elif op=='score':
                if (a,b,'noop') in ready and (a,b,'prepare') in ready:scores.add((a,b));ok=True
            elif op=='score_wait':ok=(a,b) in scores
            elif op=='solve':
                h,c=job(a,b);assert (a,b) in scores;solve.add((h,c));ok=True
            elif op=='consume':
                h,c=a,b
                if (h,c) in factor and (h,c) in solve:
                    if c>=1 and c-1+4<chunks:free[h,(c-1)%4]=(c-1)//4+1
                    done.append((h,c));ok=True
            if ok:pending[i]=next(actors[i],None);progress=True;steps+=1
        assert progress,('deadlock',producers,chunks,[x for x in pending if x])
    assert len(done)==8*chunks and len(writers)==8*chunks
    assert all(p==(h+8*c)%producers for (h,c),p in writers.items())
    assert all([c for h0,c in done if h0==h]==list(range(chunks)) for h in range(8))
    return dict(producers=producers,chunks=chunks,jobs=len(writers),actor_events=steps,complete=True)

if __name__=='__main__':
    print(json.dumps([check(p,n) for p in (8,12) for n in (2,3,5,9,512,4096)],indent=2))
