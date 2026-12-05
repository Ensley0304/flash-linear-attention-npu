#!/usr/bin/env python3
"""Private replay driver: load one traced/private C32 .o, run the fixed eight-case
input factory, and time it (or A/B/A against another object).

This is a *diagnostic* tool. It reuses the exact input factory, allocation order
and launch contract of validate.py so that numbers are comparable with it, but it
does not replace the original CPU/mixed acceptance run.

Timing is host wall around one launch + device synchronize. It is NOT msprof Task
Duration and must not be reported as one.
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

from selected_contract import ROOT, read_cases, tiling_words


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", required=True, help="case id from cases.json")
    p.add_argument("--obj", action="append", required=True, metavar="PATH[::ENTRY]",
                   help="object path, optionally followed by ::ENTRY (repeatable)")
    p.add_argument("--build", type=Path, help="build dir holding the shim receipt")
    p.add_argument("--shim", type=Path, help="explicit libreplay_acl.so")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--rounds", type=int, default=1, help="interleaved A/B rounds")
    p.add_argument("--output", type=Path)
    p.add_argument("--fp64", action="store_true", help="also run the original CPU/mixed check")
    a = p.parse_args()

    cases = [c for c in read_cases()["cases"] if c["id"] == a.case]
    if not cases:
        p.error("unknown --case")
    case = cases[0]

    import torch
    import torch_npu  # noqa: F401
    torch.npu.set_device(a.device)
    soc = torch.npu.get_device_name(a.device)
    if soc != "Ascend910_9362":
        raise RuntimeError(f"A3 guard: found {soc}")

    if a.shim:
        shim = a.shim
    else:
        if not a.build:
            p.error("--build or --shim required")
        receipt = json.loads((a.build / "selected-build.json").read_text(encoding="utf-8"))
        shim = a.build / receipt["shim"]["file"]
    lib = ct.CDLL(str(shim))
    lib.replay_load.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p)]
    lib.replay_launch_sync.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.POINTER(ct.c_void_p)]
    acl = ct.CDLL("libascendcl.so")
    acl.aclrtGetHardwareSyncAddr.argtypes = [ct.POINTER(ct.c_void_p)]
    sync = ct.c_void_p()
    if acl.aclrtGetHardwareSyncAddr(ct.byref(sync)):
        raise RuntimeError("aclrtGetHardwareSyncAddr failed")

    specs = []
    for spec in a.obj:
        path, _, entry = spec.partition("::")
        path = Path(path).resolve()
        if not entry:
            p.error(f"--obj needs ::ENTRY for {path}")
        binary, function = ct.c_void_p(), ct.c_void_p()
        if lib.replay_load(str(path).encode(), entry.encode(), ct.byref(binary), ct.byref(function)):
            raise RuntimeError(f"load failed: {path} :: {entry}")
        specs.append(dict(path=str(path), entry=entry, sha256=sha(path), function=function))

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
    initial = rand((ns, h, 128, 128), .005)
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device="npu")
    out = torch.empty(shape, dtype=torch.bfloat16, device="npu")
    final = torch.empty((ns, h, 128, 128), dtype=torch.float32, device="npu")
    tiling = torch.tensor(words, dtype=torch.uint64).view(torch.uint8).to("npu")
    factors = torch.empty(t // 32 * h * 29 * 1024, dtype=torch.uint8, device="npu")
    tensors = [q, k, v, g, beta, alog, dt, initial, workspace, out, final, tiling, factors]
    args = (ct.c_void_p * 14)(*[x.data_ptr() for x in tensors], sync.value)
    stream = torch.npu.current_stream().npu_stream

    def launch(fn):
        torch.npu.synchronize()
        before = time.perf_counter_ns()
        error = lib.replay_launch_sync(fn, blocks, stream, args)
        if error:
            raise RuntimeError(f"launch error {error}")
        torch.npu.synchronize()
        return (time.perf_counter_ns() - before) / 1000

    results = []
    for spec in specs:
        # ReplayMode 3 (h) and 4 (prepare) intentionally skip the attention output.
        writes_output = not (spec["entry"].endswith("_h") or spec["entry"].endswith("_prepare"))
        spec["writes_output"] = writes_output
        out.fill_(float("nan"))
        launch(spec["function"])
        torch.npu.synchronize()
        value = out.cpu().clone()
        finite = not int((~torch.isfinite(value.float())).sum())
        if writes_output and not finite:
            raise RuntimeError(f"nonfinite output for {spec['entry']}")
        spec["output_finite"] = finite
        spec["output_sha"] = (hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()
                              if finite else None)
        for _ in range(a.warmup):
            launch(spec["function"])
        spec["wall_us"] = []
        results.append(spec)

    for _ in range(a.rounds):
        for spec in results:
            spec["wall_us"].extend(launch(spec["function"]) for _ in range(a.repeat))

    report = dict(case=case["id"], soc=soc, blocks=blocks, mix_blocks=2 * blocks,
                  device=a.device, visible=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
                  seed=20261201, warmup=a.warmup, repeat=a.repeat, rounds=a.rounds,
                  shim=str(shim), shim_sha256=sha(shim),
                  note="host wall around one launch+sync; not msprof Task Duration",
                  variants=[dict(path=r["path"], entry=r["entry"], sha256=r["sha256"],
                                 wall_us=r["wall_us"],
                                 median_us=statistics.median(r["wall_us"]),
                                 min_us=min(r["wall_us"]), max_us=max(r["wall_us"]),
                                 writes_output=r["writes_output"],
                                 output_finite=r["output_finite"],
                                 output_sha=r["output_sha"]) for r in results])
    if a.fp64:
        sys.path.insert(0, str(ROOT / "tests/atk/chunk_kda_fwd"))
        sys.path.insert(0, str(ROOT / "tests"))
        from executor_chunk_kda_fwd import _PreparedInputs, _reference_impl
        from kda_mixed_tolerance import comparator
        torch.set_num_threads(1)
        prepared = _PreparedInputs(q=q.cpu().double(), k=k.cpu().double(), v=v.cpu().double(),
            g=g.cpu().double(), beta=beta.cpu().double(), A_log=alog.cpu().double(),
            dt_bias=dt.cpu().double(), initial_state=None,
            cu_seqlens=cu if case["varlen"] else None, chunk_indices=None, seed=20261201)
        spec = dict(layout="BSND", T=t, HV=h, K=128, chunk_size=32, scale=128 ** -.5,
            safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, epsilon=1e-6,
            output_final_state=True, disable_recompute=False,
            return_intermediate_states=False, state_v_first=False)
        expected = _reference_impl(prepared, spec)
        compare, rule = comparator(ROOT / "tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json")
        actual = out.cpu()
        report["fp64"] = dict(rule=str(rule)[:200],
                              output_mixed=compare(actual, expected[0], "attn_out"))
        report["fp64"]["result"] = bool(report["fp64"]["output_mixed"]["result"])

    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({r["entry"]: round(r["median_us"], 1) for r in report["variants"]}), flush=True)
    if a.fp64 and not report["fp64"]["result"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
