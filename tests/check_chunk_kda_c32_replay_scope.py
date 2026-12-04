"""Check attention-only timing scope without repeating profiler or FP64 work."""
import sys
import check_chunk_kda_c32_replay as replay

args=sys.argv[1:]
for h in (4,8):
    for t in (16384,131072):
        for varlen in (False,True):
            name=f'scope-{h}-{t}-'+('varlen' if varlen else 'dense')
            sys.argv=[sys.argv[0],*args,'--heads',str(h),'--tokens',str(t),
                      '--repeat','1','--result',name+'.json']
            if varlen: sys.argv+=['--varlen']
            elif h==4: sys.argv+=['--quartet']
            replay.main()
