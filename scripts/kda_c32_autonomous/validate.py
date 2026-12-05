#!/usr/bin/env python3
"""Validate actual selected private FULL entries against the original FP64/mixed rule.

Default pass/fail is the eight attention-output model cases (final export false).
Correctness runs additionally inspect state; its old strict-FP32 mixed failure
is reported separately. Wall samples are NOT msprof Task Duration results.
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
import sys
import time

from selected_contract import ROOT, read_cases, tiling_words
VALIDATOR_SOURCE=Path(__file__).read_bytes()
VALIDATOR_SHA256=hashlib.sha256(VALIDATOR_SOURCE).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--baseline-build", type=Path, help="same-input uint8 check and same-context A/B/A bracket")
    p.add_argument("--numerical-candidate", action="store_true", help="allow changed numerical path; original FP64/mixed remains mandatory")
    p.add_argument("--require-baseline-uint8",action="store_true",help="require bitwise agreement even for a numerical-family control experiment")
    p.add_argument("--diagnostic-tokens",type=int,help="extra dense boundary case; never counts as a model row")
    p.add_argument("--diagnostic-initial",action="store_true",help="extra nonzero initial-state boundary case")
    p.add_argument("--wait-idle-seconds",type=int,default=0,help="warm CPU imports, then wait without opening an NPU context")
    p.add_argument('--host-poison',action='store_true',help='copy workspace poison/NaN outputs from CPU outside timing; avoids AICPU Fill')
    p.add_argument("--case", default="all", help="all or exact ID from cases.json")
    p.add_argument("--device", type=int, default=0, help="logical device after ASCEND_RT_VISIBLE_DEVICES mapping")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--c64", action="store_true", help="also run installed public C64 P/H/F; inspect loaded OPP separately")
    p.add_argument("--skip-fp64", action="store_true", help="profiling only; no original-precision pass claim")
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'validator.py').write_bytes(VALIDATOR_SOURCE)
    if a.warmup < 0 or a.repeat < 1:
        p.error("invalid warmup/repeat")
    cases = [c for c in read_cases()["cases"] if a.case in ("all", c["id"])]
    if not cases:
        p.error("unknown --case")
    if a.diagnostic_tokens:
        if len(cases)!=1 or cases[0]["varlen"] or a.diagnostic_tokens<32 or a.diagnostic_tokens%32:
            p.error("diagnostic tokens requires one dense case and a positive multiple of32")
        cases=[dict(cases[0],tokens=a.diagnostic_tokens)]
    if a.diagnostic_initial and not a.diagnostic_tokens:
        p.error("nonzero initial is diagnostic-only; supply diagnostic tokens")
    selector=os.getenv("ASCEND_RT_VISIBLE_DEVICES","")
    if not re.fullmatch(r"\d+",selector) or not 0<=int(selector)<16:
        raise RuntimeError("select exactly one physical A3 chip via ASCEND_RT_VISIBLE_DEVICES")
    physical=int(selector)
    preflight=subprocess.run(["npu-smi","info","-t","proc-mem","-i",str(physical//2),"-c",str(physical%2)],capture_output=True,text=True,check=True)
    if re.search(r"Process id:\s*\d+",preflight.stdout) and not a.wait_idle_seconds:
        raise RuntimeError("target chip occupied; NPU context not opened")
    # NPU dependencies are deliberately loaded after argument parsing (--help is portable).
    import torch
    import torch_npu  # noqa: F401
    def fill(tensor,value):
        if a.host_poison:tensor.copy_(torch.full(tuple(tensor.shape),value,dtype=tensor.dtype,device='cpu'))
        else:tensor.fill_(value)
    idle_start=time.monotonic();last_foreign=None
    while True:
        check=subprocess.run(["npu-smi","info","-t","proc-mem","-i",str(physical//2),"-c",str(physical%2)],capture_output=True,text=True,check=True)
        pids={int(x) for x in re.findall(r"Process id:\s*(\d+)",check.stdout)}-{os.getpid()}
        now=time.monotonic()
        if pids:last_foreign=now
        if not pids and (last_foreign is None or now-last_foreign>2):break
        if not a.wait_idle_seconds or now-idle_start>a.wait_idle_seconds:
            raise RuntimeError("chip occupied after CPU imports; no NPU context opened")
        time.sleep(.5)
    torch.npu.set_device(a.device)
    soc = torch.npu.get_device_name(a.device)
    if soc != "Ascend910_9362":
        raise RuntimeError(f"A3 target guard: found {soc}; validate a different platform separately")
    build = a.build.resolve()
    receipt = json.loads((build / "selected-build.json").read_text(encoding="utf-8"))
    if receipt.get("math_changed") and not a.numerical_candidate:
        raise RuntimeError("changed numerical path requires --numerical-candidate")
    if sha(build / receipt["shim"]["file"]) != receipt["shim"]["sha256"]:
        raise RuntimeError("shim differs from build receipt")
    lib = ct.CDLL(str(build / receipt["shim"]["file"]))
    lib.replay_load.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
    lib.replay_launch_sync.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.POINTER(ct.c_void_p)]
    acl = ct.CDLL("libascendcl.so")
    acl.aclrtSetOpExecuteTimeOutWithMs.argtypes=[ct.c_uint32]
    if acl.aclrtSetOpExecuteTimeOutWithMs(30000):raise RuntimeError('private process timeout setup failed')
    acl.aclrtGetHardwareSyncAddr.argtypes = [ct.POINTER(ct.c_void_p)]
    sync = ct.c_void_p()
    if acl.aclrtGetHardwareSyncAddr(ct.byref(sync)):
        raise RuntimeError("aclrtGetHardwareSyncAddr failed")
    a.output.mkdir(parents=True, exist_ok=True)
    results = []

    def check_finite(tensor):
        return int((~torch.isfinite(tensor)).sum())

    def metrics(actual, expected):
        actual, expected = actual.double(), expected.double()
        if check_finite(actual) or check_finite(expected):
            return dict(nonfinite_actual=check_finite(actual), nonfinite_reference=check_finite(expected))
        delta = actual - expected
        rms = expected.square().mean().sqrt()
        return dict(nonfinite_actual=0, nonfinite_reference=0, max_abs=float(delta.abs().max()),
                    nrmse=float(delta.square().mean().sqrt() / rms.clamp_min(1e-30)))

    def contract(case, manifest, export_state=True):
        words,cu,blocks,size=tiling_words(case,initial=a.diagnostic_initial,export_state=export_state)
        family=manifest.get("family")
        if family in ("prepare_pool","wu_pool"):
            if case["heads"]!=8 or case["varlen"] or case["quartet"]:
                raise RuntimeError("this private pool only supports H8 dense")
            expected=8*4*(205 if family=="wu_pool" else 181)*1024+128+(9*32+12*128)*40
            if manifest.get("blocks")!=20 or manifest.get("workspace_bytes")!=expected:
                raise RuntimeError("private pool workspace/block contract differs")
            blocks=20;words[10]=blocks;size=expected
        elif family is not None:
            raise RuntimeError("unknown private family")
        return words,cu,blocks,size

    def entry_for(case, manifest):
        return case["entry"][:-5]+("_"+manifest["variant_tag"] if manifest.get("variant_tag") else "")+"_full"

    def run_case(case):
        obj = next(x for x in receipt["objects"] if x["key"] == case["key"] and x["mode"] == "full")
        path = build / obj["file"]
        expected_entry = entry_for(case,receipt)
        if sha(path) != obj["sha256"] or obj["entry"] != expected_entry:
            raise RuntimeError("selected FULL identity mismatch")
        binary, function = ct.c_void_p(), ct.c_void_p()
        if lib.replay_load(str(path).encode(), obj["entry"].encode(), ct.byref(binary), ct.byref(function)):
            raise RuntimeError(f"load failed: {case['id']}")
        torch.npu.reset_peak_memory_stats(a.device)
        setup_start=time.perf_counter_ns()
        # Keep the binary handle and every allocation alive until all work is synchronized.
        torch.manual_seed(20261201)
        t, h = case["tokens"], case["heads"]
        shape = (1, t, h, 128)

        def rand(shape, scale=1.0, bias=0.0, dtype=torch.float32):
            return (torch.randn(shape) * scale + bias).to(dtype).to("npu")

        q, k, v = [rand(shape, .05, dtype=torch.bfloat16) for _ in range(3)]
        g, beta = rand(shape, 1.25), rand((1, t, h), .35, 1.5)
        alog, dt = rand((h,), .12), rand((h * 128,), 1.65, -3.0)
        words, cu, blocks, workspace_bytes = contract(case,receipt)
        ns = len(cu) - 1
        initial = rand((ns, h, 128, 128), .005)  # generated in original RNG order, but initial flag=0
        workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device="npu")
        out = torch.empty(shape, dtype=torch.bfloat16, device="npu")
        final = torch.empty((ns, h, 128, 128), dtype=torch.float32, device="npu")
        tiling = torch.tensor(words, dtype=torch.uint64).view(torch.uint8).to("npu")
        # Preserve the old harness allocation contract. FULL does not precompute or read this stream.
        factors = torch.empty(t // 32 * h * 29 * 1024, dtype=torch.uint8, device="npu")
        tensors = [q, k, v, g, beta, alog, dt, initial, workspace, out, final, tiling, factors]
        args = (ct.c_void_p * 14)(*[x.data_ptr() for x in tensors], sync.value)
        stream = torch.npu.current_stream().npu_stream
        torch.npu.synchronize()
        setup_before_correctness_us=(time.perf_counter_ns()-setup_start)/1000
        candidate_setup_peak_allocated=int(torch.npu.max_memory_allocated(a.device))

        def launch(target=None):
            torch.npu.synchronize()
            before = time.perf_counter_ns()
            error = lib.replay_launch_sync(function if target is None else target,
                blocks if target is None else baseline_blocks, stream, args if target is None else baseline_args)
            if error:
                raise RuntimeError(f"launch error {error}: {case['id']}")
            torch.npu.synchronize()
            return (time.perf_counter_ns() - before) / 1000

        def state_snapshot(source_workspace=None):
            if not case["quartet"]:
                return final.cpu().clone()
            ring = (workspace if source_workspace is None else source_workspace).cpu()
            parts = []
            for head in range(h):
                begin = head * 4 * 181 * 1024 + (t // 32 - 1) % 4 * 180 * 1024 + 148 * 1024
                parts.append(ring[begin:begin + 32 * 1024].view(torch.bfloat16).clone())
            return torch.stack(parts).reshape(h, 2, 128, 64).permute(0, 2, 1, 3).contiguous().reshape(1, h, 128, 128)

        copies = []
        for poison in (0xa5,0x5a):
            fill(out,float("nan")); fill(final,float("nan")); fill(workspace,poison)
            launch()
            copies.append((out.cpu().clone(), state_snapshot()))
        for left, right in zip(copies[0], copies[1]):
            if not torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)):
                raise RuntimeError("same-input poisoned FULL launches differ")
        actual, state = copies[-1]
        if check_finite(actual) or check_finite(state):
            raise RuntimeError("nonfinite FULL output/state")
        baseline_function = baseline_binary = baseline_obj = None
        baseline_equal = None
        baseline_numeric = None
        if a.baseline_build:
            baseline_root = a.baseline_build.resolve()
            baseline_receipt = json.loads((baseline_root / "selected-build.json").read_text())
            baseline_obj = next(x for x in baseline_receipt["objects"] if x["key"] == case["key"] and x["mode"] == "full")
            baseline_path = baseline_root / baseline_obj["file"]
            if baseline_obj["entry"] != entry_for(case,baseline_receipt) or sha(baseline_path) != baseline_obj["sha256"]:
                raise RuntimeError("comparison baseline identity mismatch")
            baseline_binary, baseline_function = ct.c_void_p(), ct.c_void_p()
            if lib.replay_load(str(baseline_path).encode(), baseline_obj["entry"].encode(), ct.byref(baseline_binary), ct.byref(baseline_function)):
                raise RuntimeError("comparison baseline load failed")
            baseline_words, _, baseline_blocks, baseline_bytes = contract(case,baseline_receipt)
            baseline_workspace = torch.empty(baseline_bytes, dtype=torch.uint8, device="npu")
            baseline_tiling = torch.tensor(baseline_words, dtype=torch.uint64).view(torch.uint8).to("npu")
            baseline_args = (ct.c_void_p * 14)(*[x.data_ptr() for x in [q,k,v,g,beta,alog,dt,initial,baseline_workspace,out,final,baseline_tiling,factors]],sync.value)
            fill(out,float("nan")); fill(final,float("nan")); fill(baseline_workspace,0x5a)
            launch(baseline_function)
            baseline_output, baseline_state = out.cpu(), state_snapshot(baseline_workspace)
            baseline_equal = all(torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
                for left, right in ((actual, baseline_output), (state, baseline_state)))
            if not baseline_equal and (not a.numerical_candidate or a.require_baseline_uint8):
                raise RuntimeError("candidate/baseline output or state uint8 mismatch")
            baseline_numeric = dict(output=metrics(actual,baseline_output),state=metrics(state,baseline_state))
        timing_words, _, _, _ = contract(case,receipt,export_state=False)
        timing_tiling = torch.tensor(timing_words, dtype=torch.uint64).view(torch.uint8).to("npu")
        args[11] = timing_tiling.data_ptr()
        if baseline_function is not None:
            baseline_timing_tiling = torch.tensor(contract(case,baseline_receipt,export_state=False)[0], dtype=torch.uint64).view(torch.uint8).to("npu")
            baseline_args[11] = baseline_timing_tiling.data_ptr()
        baseline_wall = None
        measurement_begin=time.monotonic()
        if baseline_function is not None:
            for _ in range(a.warmup):
                launch(baseline_function)
            baseline_wall = [launch(baseline_function) for _ in range(a.repeat)]
        for _ in range(a.warmup):
            launch()
        begin = time.monotonic()
        wall = [launch() for _ in range(a.repeat)]
        end = time.monotonic()
        if not torch.equal(out.cpu().contiguous().view(torch.uint8), actual.contiguous().view(torch.uint8)):
            torch.save(dict(correctness=actual,timed=out.cpu(),state=state,case=case,loaded=obj),a.output/"timing-mismatch.pt")
            raise RuntimeError("attention-only timed output differs")
        bracket_wall = None
        if baseline_function is not None:
            for _ in range(a.warmup):
                launch(baseline_function)
            bracket_wall = [launch(baseline_function) for _ in range(a.repeat)]
        measurement_end=time.monotonic()
        result = dict(case=case["id"], soc=soc, physical_selector=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
                      logical_device=a.device, blocks=blocks, mix_blocks=2 * blocks, seed=20261201,
                      loaded=dict(path=str(path), entry=obj["entry"], sha256=obj["sha256"]),
                      all_input_pointers_raw=True, timing_final_state=False, finite_output_state=True,
                      poisoned_repeat_uint8_equal=True, wall_us=wall, c32_timing_window=dict(begin_monotonic=begin, end_monotonic=end),
                      precision_pass=None, auxiliary_state_required_for_model=False)
        result.update(workspace_bytes=workspace_bytes,unused_harness_factor_bytes=factors.numel(),
                      setup_before_correctness_us=setup_before_correctness_us,
                      candidate_setup_peak_allocated=candidate_setup_peak_allocated)
        result.update(route_family=receipt.get("family","selected_g5"),strategy=receipt.get("strategy"),
                      producer_count=receipt.get("producer_count"))
        result.update(validator_sha256=VALIDATOR_SHA256,host_poison=a.host_poison,physical_chip=physical,
                      model_case=not bool(a.diagnostic_tokens),diagnostic_tokens=a.diagnostic_tokens,
                      diagnostic_initial=a.diagnostic_initial)
        if baseline_obj is not None:
            result.update(baseline_loaded=baseline_obj, baseline_wall_us=baseline_wall,
                          baseline_bracket_wall_us=bracket_wall, baseline_uint8_equal=baseline_equal,
                          baseline_numeric=baseline_numeric, changed_numerics=bool(receipt.get("math_changed")))
        c64_out = None
        if a.c64:
            from fla_npu.ops.ascendc import chunk_kda_fwd

            def c64():
                return chunk_kda_fwd(q, k, v, g, beta, 128 ** -.5, 64, layout="BSND", initial_state=initial if a.diagnostic_initial else None,
                    output_final_state=False, cu_seqlens=cu if case["varlen"] else None, chunk_indices=None,
                    safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True, A_log=alog, dt_bias=dt,
                    disable_recompute=False, return_intermediate_states=False, state_v_first=False,
                    epsilon=1e-6, use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                    allow_neg_eigval=False, use_exp2=True)

            for _ in range(a.warmup):
                c64()
            torch.npu.synchronize()
            c64_wall = []
            for _ in range(a.repeat):
                before = time.perf_counter_ns(); value = c64(); torch.npu.synchronize()
                c64_wall.append((time.perf_counter_ns() - before) / 1000)
            c64_out = value[0].cpu()
            measurement_end=time.monotonic()
            result["c64_wall_us"] = c64_wall
            result["c64_identity_note"] = "Installed C64 route: separately verify package/OPP; wall is not Task Duration."
            import fla_npu
            mapped = set()
            for line in Path("/proc/self/maps").read_text().splitlines():
                part = line.split()[-1]
                if part.startswith("/") and any(x in part for x in ("fla_npu", "libcust_", "liboptiling")) and Path(part).is_file():
                    mapped.add(part)
            result["c64_runtime_identity"] = dict(package=str(fla_npu.__file__),
                custom_opp=os.getenv("ASCEND_CUSTOM_OPP_PATH"),
                mapped_libraries={x: sha(x) for x in sorted(mapped)})
        result["measurement_windows"]=[dict(scope="all timed brackets, warmups and optional C64",begin_monotonic=measurement_begin,end_monotonic=measurement_end)]
        if not a.skip_fp64:
            sys.path.insert(0, str(ROOT / "tests/atk/chunk_kda_fwd"))
            sys.path.insert(0, str(ROOT / "tests"))
            from executor_chunk_kda_fwd import _PreparedInputs, _reference_impl
            from kda_mixed_tolerance import comparator
            torch.set_num_threads(1)
            prepared = _PreparedInputs(q=q.cpu().double(), k=k.cpu().double(), v=v.cpu().double(),
                g=g.cpu().double(), beta=beta.cpu().double(), A_log=alog.cpu().double(), dt_bias=dt.cpu().double(),
                initial_state=initial.cpu().double() if a.diagnostic_initial else None,
                cu_seqlens=cu if case["varlen"] else None, chunk_indices=None, seed=20261201)
            spec = dict(layout="BSND", T=t, HV=h, K=128, chunk_size=32, scale=128 ** -.5,
                safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True, use_qk_l2norm_in_kernel=True,
                use_beta_sigmoid_in_kernel=True, epsilon=1e-6, output_final_state=True,
                disable_recompute=False, return_intermediate_states=False, state_v_first=False)
            expected = _reference_impl(prepared, spec)
            compare, rule = comparator(ROOT / "tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json")
            output_mixed = compare(actual, expected[0], "attn_out")
            result.update(output_fp64=metrics(actual, expected[0]), state_fp64=metrics(state, expected[1]),
                          mixed_rule=rule, output_mixed=output_mixed,
                          state_mixed_auxiliary=compare(state.float(), expected[1], "final_state_auxiliary"),
                          precision_pass=bool(output_mixed["result"]))
            if c64_out is not None:
                result["c64_output_fp64"] = metrics(c64_out, expected[0])
                result["c64_output_mixed"] = compare(c64_out, expected[0], "attn_out")
        return result

    for case in cases:
        result = run_case(case)
        results.append(result)
        (a.output / (case["id"] + ".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(dict(case=case["id"], precision_pass=result["precision_pass"], entry=result["loaded"]["entry"])), flush=True)
        torch.npu.empty_cache()
    overall = None if a.skip_fp64 else all(x["precision_pass"] is True for x in results)
    (a.output / "summary.json").write_text(json.dumps(dict(cases=len(results), precision_pass=overall,
        formal_atk_runner=False, performance_target_verified=False,
        note="Use msprof ordered task sums for performance; optional FP32 state strict mixed is separate."), indent=2) + "\n", encoding="utf-8")
    if overall is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
