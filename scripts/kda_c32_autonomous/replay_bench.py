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


CUBE_FIELDS = ["total", "chunks", "wait_factors", "score", "S3_state_D", "S8a_E",
               "wait_MA", "S5_to_S8b", "wait_state", "seq", "pair", "S8b"]
VEC_FIELDS = ["total", "chunks", "prepare", "lookahead", "free", "score_wait", "solve",
              "factor_wait", "wait_D", "correct", "solve_wait", "wait_delta", "update",
              "seq", "pair", "S7_delta_enqueue", "S7_compute", "S7_store", "S7_notify",
              "S7_state_publish", "S7_free_publish"]


def decode_cycles(final):
    """Decode KDA_PC_TRACE_SAFE aggregate counters from the finalState buffer.

    AIC lane: block group -> offset group*3*256 with header 0x50435443.
    AIV lane: block group, lane l -> offset (group*3+1+l)*256, header 0x50435452.
    """
    import numpy as np
    raw = final.cpu().numpy().reshape(-1).view(np.uint8)
    words = raw.view(np.int64)
    out = dict(not_applicable=False, cube=[], vec=[])
    for slot in range(len(raw) // 256):
        base = slot * 32
        head = int(words[base])
        if head == 0x50435443:
            values = [int(v) for v in words[base + 1:base + 13]]
            out["cube"].append(dict(zip(CUBE_FIELDS, values), offset_bytes=slot * 256))
        elif head == 0x50435452:
            values = [int(v) for v in words[base + 1:base + 22]]
            out["vec"].append(dict(zip(VEC_FIELDS, values), offset_bytes=slot * 256))
    if not out["cube"] and not out["vec"]:
        out["not_applicable"] = True
        out["reason"] = "no KDA_PC_TRACE_SAFE records (needs quartet + output_final_state)"
    return out


def decode_trace(factors, heads, blocks):
    """Decode KDA_REPLAY_SPARSE_TRACE records.

    Record r = (((seq*heads+head)*blocks+group)*3+lane)*5+sample; word i of a
    record sits at r*1024 + (i//8)*128 + (i%8)*4 because DAV2201 bypass writes
    only touch the first 32 B of each 128 B segment.
    """
    import numpy as np
    raw = factors.cpu().numpy().reshape(-1).view(np.uint8)
    words = raw.view(np.uint32)
    magic = 0x52504C59
    hits = []
    for base in range(0, (len(raw) // 1024)):
        if int(words[base * 256]) == magic:
            hits.append(base)
    records = []
    for base in hits:
        off = base * 256
        ticks = [int(words[off + (i // 8) * 32 + (i % 8)]) for i in range(32)]
        seq, head, chunk = ticks[1], ticks[2], ticks[3]
        ordinal = base - (base % 1)
        lane = (ordinal // 5) % 3
        group = (ordinal // (5 * 3)) % blocks
        head_index = (ordinal // (5 * 3 * blocks)) % max(heads, 1)
        sample = ordinal % 5
        deltas = {}
        for i in range(4, 32):
            prev = ticks[i - 1] if i > 4 else ticks[4]
            deltas[str(i - 4)] = (int(ticks[i]) - int(prev)) & 0xFFFFFFFF
        records.append(dict(ordinal=ordinal, seq=seq, head=head, chunk=chunk,
                            sample=sample, lane=lane, group=group,
                            head_index=head_index, ticks=ticks[4:], deltas=deltas))
    records.sort(key=lambda r: (r["sample"], r["group"], r["lane"]))
    return dict(records=records, count=len(records))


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
    p.add_argument("--dump-trace", action="store_true",
                   help="decode KDA_REPLAY_SPARSE_TRACE records from the factors buffer")
    p.add_argument("--dump-cycles", action="store_true",
                   help="decode KDA_PC_TRACE aggregate per-task counters from finalState")
    p.add_argument("--allow-soc", default="", metavar="SOC",
                   help="accept this SoC name instead of Ascend910_9362")
    p.add_argument("--dump-ring", type=Path,
                   help="write the workspace record ring to this .npy for offline analysis")
    a = p.parse_args()

    cases = [c for c in read_cases()["cases"] if c["id"] == a.case]
    if not cases:
        p.error("unknown --case")
    case = cases[0]

    import torch
    import torch_npu  # noqa: F401
    torch.npu.set_device(a.device)
    soc = torch.npu.get_device_name(a.device)
    accepted = {"Ascend910_9362"} | ({a.allow_soc} if a.allow_soc else set())
    if soc not in accepted:
        raise RuntimeError(f"target guard: found {soc}; pass --allow-soc {soc}")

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
    if a.dump_trace:
        # KDA_REPLAY_SPARSE_TRACE writes its records after the replay stream:
        # (seqLen/Chunk)*heads*PcReplayBytes, one 1 KiB record per
        # (seq, head, block, lane, sample). Give it its own tail.
        tail = ns * h * blocks * 3 * 5 * 1024 + 4 * 1024 * 1024
        factors = torch.zeros(t // 32 * h * 29 * 1024 + tail, dtype=torch.uint8, device="npu")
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
    if a.dump_ring:
        import numpy as np
        a.dump_ring.parent.mkdir(parents=True, exist_ok=True)
        np.save(a.dump_ring, workspace.cpu().numpy())
        report["ring_dump"] = dict(path=str(a.dump_ring), bytes=int(workspace.numel()))
        print(json.dumps(report["ring_dump"]), flush=True)
    if a.dump_trace:
        report["trace"] = decode_trace(factors, h, blocks)
        if a.output:
            a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["trace"], ensure_ascii=False), flush=True)
    if a.dump_cycles:
        report["cycles"] = decode_cycles(final)
        if a.output:
            a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        cube = report["cycles"]["cube"]
        vec = report["cycles"]["vec"]
        summary = dict(cube_records=len(cube), vec_records=len(vec))
        if cube:
            totals = [c["total"] for c in cube]
            summary["cube_total_cycles_median"] = statistics.median(totals)
        if vec:
            summary["vec_total_cycles_median"] = statistics.median([v["total"] for v in vec])
        print(json.dumps(summary), flush=True)
    if a.fp64 and not report["fp64"]["result"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
