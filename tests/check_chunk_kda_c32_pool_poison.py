"""One-context adversarial initialization; no performance claim from this run."""
import argparse,sys
from pathlib import Path
import check_chunk_kda_c32_replay as harness
p=argparse.ArgumentParser()
for k in ('old','bulk','slots','bridges','pool','output'):p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
for tokens,initial in [(n*32,i) for n in (2,3,5,9) for i in (False,True)]+[(16384,False),(131072,False)]:
    label=f't{tokens}-'+('initial' if initial else 'zero')
    sys.argv=['pool-poison','--directory',str(a.old),'--full-bulk-directory',str(a.bulk),
        '--slot-directory',str(a.slots),'--bridge-directory',str(a.bridges),'--bridge-configs','dl','dgl',
        '--pool-directory',str(a.pool),'--pool-poison-check','--selected-full','pool12','--sync-base',
        '--heads','8','--tokens',str(tokens),'--repeat','1','--result',str(a.output/(label+'.json'))]
    if initial:sys.argv+=['--initial']
    harness.main()
