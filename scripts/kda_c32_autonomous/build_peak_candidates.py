#!/usr/bin/env python3
"""Rebuild accepted controls, then select six unchanged configs plus H8 CubeCorr.

This creates a new direct-test index and never overwrites frozen baseline objects.
"""
import argparse,json,subprocess,sys
from pathlib import Path
from selected_contract import ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('use a fresh candidate directory')
    a.output.mkdir(parents=True)
    baseline=a.output/'baseline-rebuild'
    subprocess.run([sys.executable,str(Path(__file__).with_name('build_final_candidates.py')),'--output',str(baseline)],cwd=ROOT,check=True)
    old=json.loads((baseline/'final-build-index.json').read_text())
    assert len(old['configs'])==7 and all(x['byte_equal_measured_object'] for x in old['configs'])
    h8=a.output/'h8-cube-b2'
    subprocess.run([sys.executable,str(Path(__file__).with_name('build_peak_state_map.py')),'--output',str(h8),'--variant-tag','peakfull1'],cwd=ROOT,check=True)
    receipt=json.loads((h8/'map-build.json').read_text());sha=receipt['objects'][0]['sha256']
    assert sha=='0d1653a6a61a122a327070e78e56dcda7b81654c8f0e36e191fe861a2900658e'
    selected=[]
    for c in old['configs']:
        control=Path(c['receipt']);chosen=h8/'map-build.json' if c['id']=='h8-dense' else control
        r=json.loads(chosen.read_text())
        selected.append(dict(id=c['id'],cases=c['cases'],receipt=str(chosen),baseline_receipt=str(control),
            object_sha256=r['objects'][0]['sha256'],baseline_object_sha256=c['object_sha256'],changed=c['id']=='h8-dense'))
    result=dict(scope='private direct candidate; fresh eight precision/performance still required',baseline_commit='cd71a56c69763b5a7d1179a50de0a6a16a34fbe4',
        configs=selected,all_seven_baseline_rebuilds_byte_equal=True,goal_complete=False)
    (a.output/'peak-build-index.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
