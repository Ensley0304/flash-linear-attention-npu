#!/usr/bin/env python3
"""Compile fixed 1/20 and 14/20 instances from the real public entry, no launch."""
import argparse,hashlib,json,os,re,subprocess
from pathlib import Path

OP=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists();a.output.mkdir(parents=True)
    sdk=Path(os.environ['ASCEND_HOME_PATH']);source=OP/'op_kernel/flash_kda_fwd_c32.cpp'
    text=source.read_text();assert text.count('template<uint32_t NATIVE_VARIANT,uint32_t ACTIVE_AIC>')==1
    includes=['-I'+str(sdk/s) for s in ('include','asc','asc/include','asc/include/basic_api','aarch64-linux/ascendc/include/highlevel_api')]
    includes+=['-I'+str(OP/'op_kernel')];records=[]
    for variant in (1,14):
        entry=a.output/f'variant-{variant}.cpp';binary=entry.with_suffix('.o')
        fixed=text.replace('template<uint32_t NATIVE_VARIANT,uint32_t ACTIVE_AIC>','')
        # Standalone ccec does not run the CANN template-registration rewrite.
        # This probe checks device math/body only; real SDK keys are a separate
        # full-package gate, not asserted by this compiler preflight.
        fixed=fixed.replace('#include "flash_kda_fwd_c32_tiling_key.h"','// SDK registration excluded only in standalone math preflight')
        marker='    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);'
        fixed=fixed.replace(marker,f'    constexpr uint32_t NATIVE_VARIANT={variant},ACTIVE_AIC=20;\n'+marker)
        entry.write_text(fixed)
        command=['bisheng','-xcce','-std=c++17','-O2','--cce-aicore-arch=dav-c220','--cce-aicore-only','--cce-auto-sync=off',*includes,'-c',str(entry),'-o',str(binary)]
        with entry.with_suffix('.log').open('w') as f:r=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
        assert r.returncode==0,str(entry.with_suffix('.log'))
        records.append(dict(variant=variant,active=20,command=command,source_sha256=sha(entry),binary_sha256=sha(binary)))
    report=dict(scope='CPU compilation only: fixed instances of the new full public body; not SDK package or NPU acceptance',
        public_entry_sha256=sha(source),snapshot_sha256=sha(OP/'source-provenance.json'),records=records,NPU_context=False,
        standalone_sdk_registration_header_excluded=True,SDK_key_acceptance=False)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
