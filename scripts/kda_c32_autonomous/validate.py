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
from pathlib import Path
import sys
import time

from selected_contract import ROOT, read_cases, tiling_words


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--baseline-build", type=Path, help="same-input uint8 check and same-context A/B/A bracket")
    p.add_argument("--case", default="all", help="all or exact ID from cases.json")
    p.add_argument("--device", type=int, default=0, help="logical device after ASCEND_RT_VISIBLE_DEVICES mapping")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--c64", action="store_true", help="also run installed public C64 P/H/F; inspect loaded OPP separately")
    p.add_argument("--skip-fp64", action="store_true", help="profiling only; no original-precision pass claim")
    a = p.parse_args()
    if a.warmup < 0 or a.repeat < 1:
        p.error("invalid warmup/repeat")
    cases = [c for c in read_cases()["cases"] if a.case in ("all", c["id"])]
    if not cases:
        p.error("unknown --case")
    # NPU dependencies are deliberately loaded after argument parsing (--help is portable).
    import torch
    import torch_npu  # noqa: F401
    torch.npu.set_device(a.device)
    soc = torch.npu.get_device_name(a.device)
    if soc != "Ascend910_9362":
        raise RuntimeError(f"A3 target guard: found {soc}; validate a different platform separately")
    build = a.build.resolve()
    receipt = json.loads((build / "selected-build.json").read_text(encoding="utf-8"))
    if sha(build / receipt["shim"]["file"]) != receipt["shim"]["sha256"]:
        raise RuntimeError("shim differs from build receipt")
    lib = ct.CDLL(str(build / receipt["shim"]["file"]))
    lib.replay_load.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
    lib.replay_launch_sync.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.POINTER(ct.c_void_p)]
    acl = ct.CDLL("libascendcl.so")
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

    def run_case(case):
        obj = next(x for x in receipt["objects"] if x["key"] == case["key"] and x["mode"] == "full")
        path = build / obj["file"]
        expected_entry = case["entry"][:-5] + ("_" + receipt["variant_tag"] if receipt.get("variant_tag") else "") + "_full"
        if sha(path) != obj["sha256"] or obj["entry"] != expected_entry:
            raise RuntimeError("selected FULL identity mismatch")
        binary, function = ct.c_void_p(), ct.c_void_p()
        if lib.replay_load(str(path).encode(), obj["entry"].encode(), ct.byref(binary), ct.byref(function)):
            raise RuntimeError(f"load failed: {case['id']}")
        # Keep the binary handle and every allocation alive until all work is synchronized.
        torch.manual_seed(20261201)
        t, h = case["tokens"], case["heads"]
        shape = (1, t, h, 128)

        def rand(shape, scale=1.0, bias=0.0, dtype=torch.float32):
            return (torch.randn(shape) * scale + bias).to(dtype).to("npu")

        q, k, v = [rand(shape, .05, dtype=torch.bfloat16) for _ in range(3)]
        g, beta = rand(shape, 1.25), rand((1, t, h), .35, 1.5)
        alog, dt = rand((h,), .12), rand((h * 128,), 1.65, -3.0)
        words, cu, blocks, workspace_bytes = tiling_words(case)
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

        def launch(target=None):
            torch.npu.synchronize()
            before = time.perf_counter_ns()
            error = lib.replay_launch_sync(function if target is None else target, blocks, stream, args)
            if error:
                raise RuntimeError(f"launch error {error}: {case['id']}")
            torch.npu.synchronize()
            return (time.perf_counter_ns() - before) / 1000

        def state_snapshot():
            if not case["quartet"]:
                return final.cpu().clone()
            ring = workspace.cpu()
            parts = []
            for head in range(h):
                begin = head * 4 * 181 * 1024 + (t // 32 - 1) % 4 * 180 * 1024 + 148 * 1024
                parts.append(ring[begin:begin + 32 * 1024].view(torch.bfloat16).clone())
            return torch.stack(parts).reshape(h, 2, 128, 64).permute(0, 2, 1, 3).contiguous().reshape(1, h, 128, 128)

        copies = []
        for _ in range(2):
            out.fill_(float("nan")); final.fill_(float("nan")); workspace.fill_(0xa5)
            launch()
            copies.append((out.cpu().clone(), state_snapshot()))
        for left, right in zip(copies[0], copies[1]):
            if not torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)):
                raise RuntimeError("same-input poisoned FULL launches differ")
        actual, state = copies[-1]
        if check_finite(actual) or check_finite(state):
            raise RuntimeError("nonfinite FULL output/state")
        baseline_function = baseline_binary = baseline_obj = None
        if a.baseline_build:
            baseline_root = a.baseline_build.resolve()
            baseline_receipt = json.loads((baseline_root / "selected-build.json").read_text())
            if baseline_receipt.get("variant_tag"):
                raise RuntimeError("comparison baseline must be the frozen selected build")
            baseline_obj = next(x for x in baseline_receipt["objects"] if x["key"] == case["key"] and x["mode"] == "full")
            baseline_path = baseline_root / baseline_obj["file"]
            if baseline_obj["entry"] != case["entry"] or sha(baseline_path) != baseline_obj["sha256"]:
                raise RuntimeError("comparison baseline identity mismatch")
            baseline_binary, baseline_function = ct.c_void_p(), ct.c_void_p()
            if lib.replay_load(str(baseline_path).encode(), baseline_obj["entry"].encode(), ct.byref(baseline_binary), ct.byref(baseline_function)):
                raise RuntimeError("comparison baseline load failed")
            out.fill_(float("nan")); final.fill_(float("nan")); workspace.fill_(0x5a)
            launch(baseline_function)
            for left, right in ((actual, out.cpu()), (state, state_snapshot())):
                if not torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)):
                    raise RuntimeError("candidate/baseline output or state uint8 mismatch")
        timing_words, _, _, _ = tiling_words(case, export_state=False)
        timing_tiling = torch.tensor(timing_words, dtype=torch.uint64).view(torch.uint8).to("npu")
        args[11] = timing_tiling.data_ptr()
        baseline_wall = None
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
            raise RuntimeError("attention-only timed output differs")
        bracket_wall = None
        if baseline_function is not None:
            for _ in range(a.warmup):
                launch(baseline_function)
            bracket_wall = [launch(baseline_function) for _ in range(a.repeat)]
        result = dict(case=case["id"], soc=soc, physical_selector=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
                      logical_device=a.device, blocks=blocks, mix_blocks=2 * blocks, seed=20261201,
                      loaded=dict(path=str(path), entry=obj["entry"], sha256=obj["sha256"]),
                      all_input_pointers_raw=True, timing_final_state=False, finite_output_state=True,
                      poisoned_repeat_uint8_equal=True, wall_us=wall, c32_timing_window=dict(begin_monotonic=begin, end_monotonic=end),
                      precision_pass=None, auxiliary_state_required_for_model=False)
        if baseline_obj is not None:
            result.update(baseline_loaded=baseline_obj, baseline_wall_us=baseline_wall,
                          baseline_bracket_wall_us=bracket_wall, baseline_uint8_equal=True)
        c64_out = None
        if a.c64:
            from fla_npu.ops.ascendc import chunk_kda_fwd

            def c64():
                return chunk_kda_fwd(q, k, v, g, beta, 128 ** -.5, 64, layout="BSND", initial_state=None,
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
        if not a.skip_fp64:
            sys.path.insert(0, str(ROOT / "tests/atk/chunk_kda_fwd"))
            sys.path.insert(0, str(ROOT / "tests"))
            from executor_chunk_kda_fwd import _PreparedInputs, _reference_impl
            from kda_mixed_tolerance import comparator
            torch.set_num_threads(1)
            prepared = _PreparedInputs(q=q.cpu().double(), k=k.cpu().double(), v=v.cpu().double(),
                g=g.cpu().double(), beta=beta.cpu().double(), A_log=alog.cpu().double(), dt_bias=dt.cpu().double(),
                initial_state=None, cu_seqlens=cu if case["varlen"] else None, chunk_indices=None, seed=20261201)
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
