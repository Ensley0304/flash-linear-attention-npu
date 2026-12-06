from pathlib import Path
import json,subprocess,sys
b=Path('/data/codex-kda-c32-peak-a3-20261206');s=b/'source';(b/'artifacts').mkdir(parents=True,exist_ok=True)
common=['--case','h8-t16384-dense','--y-full-fix','--packed-gamma','--prepare-batch','on','--gate-input-batch','--gate-preindex','--gate-prefix-repeat-scan','--single-free']
for name,bands,tag in [('native-b1-cd71-anchor-v1',1,'npidx1'),('native-b2-p4-control-v1',2,'peakp4base1')]:
 assert not (b/name).exists();args=[sys.executable,str(s/'scripts/kda_c32_autonomous/build_native_resident.py'),'--output',str(b/name),'--value-bands',str(bands),'--variant-tag',tag,*common]
 print('START',name,flush=True)
 with (b/'artifacts'/('build-'+name+'.log')).open('w') as f:subprocess.run(args,cwd=s,stdout=f,stderr=subprocess.STDOUT,check=True)
 r=json.loads((b/name/'map-build.json').read_text())
 if bands==1:assert r['objects'][0]['sha256']=='409fdbfaa0b61f0e90a5d6837410463d2bdaecdc023672e45a89bc0e6541f5d4'
 print('END',name,r['objects'][0]['sha256'],flush=True)
