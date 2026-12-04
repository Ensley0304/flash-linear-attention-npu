"""Record installed C64 search order and immutable operator artifact hashes."""
import hashlib
import json
import os
from pathlib import Path
import sys
import fla_npu

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
package=Path(fla_npu.__file__).parent
roots=[Path(s) for s in os.environ.get('ASCEND_CUSTOM_OPP_PATH','').split(':') if s]
manifest=dict(package=str(package),vendor_search_order=[str(p) for p in roots],
              package_libraries={},operators={})
for p in package.glob('*.so'): manifest['package_libraries'][str(p)]=digest(p)
for op in ('chunk_kda_fwd_prepare','chunk_fwd_h','chunk_kda_fwd_finalize'):
    layers=[]
    for root in roots:
        base=root/'op_impl/ai_core/tbe'
        config=base/'kernel/config/ascend910_93'/(op+'.json')
        if not config.exists(): continue
        files=[config]+sorted((base/'kernel/ascend910_93'/op).glob('*'))
        files+=[p for p in (root/'op_api/lib').glob('*.so')]
        files+=[p for p in (root/'op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64').glob('*.so')]
        bins=[dict(binInfo=b.get('binInfo'),input_dtypes=[(i.get('name'),i.get('dtype'))
            for i in b.get('inputs',[])]) for b in json.loads(config.read_text()).get('binList',[])]
        layers.append(dict(root=str(root),files={str(p):digest(p) for p in files if p.is_file()},bins=bins))
    manifest['operators'][op]=layers
Path(sys.argv[1]).write_text(json.dumps(manifest,indent=2))
if len(sys.argv)>2:
    old=json.loads(Path(sys.argv[2]).read_text())
    for key in ('package','vendor_search_order','package_libraries'):
        assert manifest[key]==old[key],('artifact provenance changed',key)
    for op,layers in old['operators'].items():
        current=manifest['operators'][op]
        assert [(x['root'],x['files']) for x in layers]==[(x['root'],x['files']) for x in current],op
    print('MATCH: all original package/library/OPP file hashes and search order',flush=True)
