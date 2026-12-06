#!/usr/bin/env python3
"""Rebuild only the standard H8 dense binary, then package the full public parent.

Requires an existing task-owned configured build and exact round59 seven-object
proof. Preserves the previous H8 binary and cache stamps; never edits a venv.
"""
import argparse,hashlib,json,os,re,shutil,subprocess,sys
from pathlib import Path
from selected_contract import ROOT

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('configured-build','baseline-proof','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();build=a.configured_build.resolve()
    if a.output.exists():p.error('use a fresh output directory')
    cache=(build/'CMakeCache.txt').read_text()
    assert 'CMAKE_HOME_DIRECTORY:INTERNAL='+str(ROOT.resolve())+'\n' in cache
    assert shutil.disk_usage(build).free>=16*1024**3
    prior=json.loads(a.baseline_proof.read_text());configs=prior['objects'];assert len(configs)==7
    for row in configs:
        binary=Path(row['binary']).resolve()
        assert binary.is_relative_to(build) and sha(binary)==row['sha256']
    chosen=next(row for row in configs if row['config']=='h8-dense')
    op=Path(chosen['binary']).parent.name;assert op=='kda_c32_h8_dense'
    a.output.mkdir(parents=True);saved=a.output/'previous';saved.mkdir()
    shutil.copyfile(Path(__file__),a.output/Path(__file__).name)
    shutil.copyfile(chosen['binary'],saved/'h8-dense.o')
    assert sha(saved/'h8-dense.o')==chosen['sha256']
    stamps=[]
    binary_stamp=build/'binary/ascend910_93/gen'/(op+'_ascend910_93_0.done')
    for path in (build/'binary/ascend910_93/src'/op/(op+'_ascend910_93_src_copy.done'),
                 build/'binary/ascend910_93/src/chunk_kda_fwd_fused/chunk_kda_fwd_fused_ascend910_93_src_copy.done',
                 binary_stamp):
        assert path.resolve().is_relative_to(build)
        if not path.exists():
            # A previous failed compiler can leave no binary-complete marker.
            # All seven prior object hashes were checked above, before mutation.
            assert path==binary_stamp
            stamps.append(dict(original=str(path),already_absent=True));continue
        assert path.is_file()
        destination=saved/path.name;assert not destination.exists()
        path.rename(destination);stamps.append(dict(original=str(path),saved=str(destination)))
    # The repository's generated compile script leaves this job-local stop flag
    # after any failed opcode compilation. Preserve it before a checked retry.
    stop=build/'binary/ascend910_93/gen/compile_stop.flag'
    if stop.exists():
        assert stop.is_file() and stop.resolve().is_relative_to(build)
        destination=saved/stop.name;assert not destination.exists()
        stop.rename(destination);stamps.append(dict(original=str(stop),saved=str(destination)))
    (a.output/'stamp-invalidation.json').write_text(json.dumps(stamps,indent=2)+'\n')
    env=dict(os.environ,PATH=str(Path(sys.executable).parent)+':'+os.environ['PATH'])
    command=['cmake','--build',str(build),'--target',op+'_ascend910_93','-j8']
    print('BUILD_H8_BAND2',flush=True)
    with (a.output/'binary.log').open('w') as f:
        subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=900)
    cpp=ROOT/'fla/ops/ascendc/kda'/op/'op_kernel'/(op+'.cpp')
    copied=build/'binary/ascend910_93/src'/op/'op_kernel'/(op+'.cpp')
    assert sha(cpp)==sha(copied)
    assert b'NativeH8CubeCorr::Run' in copied.read_bytes()
    sources={cpp.relative_to(ROOT).as_posix():sha(cpp)}
    todo=[ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_kernel/arch22/chunk_kda_fwd_32_native_h8_cube_corr.h']
    while todo:
        source=todo.pop();rel=source.relative_to(ROOT).as_posix()
        if rel in sources:continue
        sources[rel]=sha(source)
        binary_source=build/'binary/ascend910_93/src/chunk_kda_fwd_fused'/source.relative_to(ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused')
        assert binary_source.is_file() and sha(binary_source)==sources[rel],str(binary_source)
        for name in re.findall(r'^#include "([^"]+)"',source.read_text(),re.M):
            dependency=(source.parent/name).resolve()
            if dependency.is_relative_to(ROOT) and dependency.is_file():todo.append(dependency)
    plan=ROOT/'fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_host/native/chunk_kda_c32_plan.h'
    assert 'case Variant::H8Dense: return 14969856;' in plan.read_text()
    sources[plan.relative_to(ROOT).as_posix()]=sha(plan)
    with (a.output/'package.log').open('w') as f:
        subprocess.run(['cmake','--build',str(build),'--target','package','-j8'],cwd=ROOT,
            env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=900)
    objects=[]
    for row in configs:
        digest=sha(row['binary']);changed=row['config']=='h8-dense'
        assert (digest!=row['sha256'])==changed
        objects.append(dict(config=row['config'],operator=row['operator'],binary=row['binary'],sha256=digest,
            prior_sha256=row['sha256'],changed=changed))
    run=build/'fla_npu_linux-aarch64.run';shutil.copyfile(run,a.output/run.name)
    report=dict(scope='standard H8 B2 CubeCorr; six exact standard objects preserved; no NPU acceptance yet',
        run=str(a.output/run.name),sha256=sha(a.output/run.name),bytes=run.stat().st_size,objects=objects,
        source_sha256=sources,workspace_bytes=14969856,peak_math_commit='91be9f555703ef92c5e2c3fbb2322d43b3d39f97',
        six_other_objects_byte_equal=True,baseline_proof_sha256=sha(a.baseline_proof),
        source_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True))
    (a.output/'build-proof.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('run','sha256','bytes','six_other_objects_byte_equal')}),flush=True)

if __name__=='__main__':main()
