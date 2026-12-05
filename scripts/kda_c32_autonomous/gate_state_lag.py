#!/usr/bin/env python3
"""Numerical gate for the state-hand-back one-generation lag.

Kernel today, per chunk j:
    H_j   = BF16(gamma_{j-1} * H_{j-1} + Delta_{j-1})           # state in the record
    D_j   = Kplus_j @ BF16(H_j)
Proposed:
    D_j   = BF16(Kplus_j * gamma_{j-1}) @ BF16(H_{j-1})
            + Kplus_j @ BF16(Delta_{j-1})
The Ccorr rounding point BF16(beta * (V - D)) does not move; only how D is formed.

This script simulates both under the kernel's BF16 rounding points, against the
unchanged FP64 reference and the unchanged original mixed comparator. It is a
screening gate only: the score path is simulated in FP32, so the absolute
numbers are slightly optimistic for both modes equally.
"""
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path("/data/deepseek-kda-c32-20261205/source")
sys.path.insert(0, str(ROOT / "tests/atk/chunk_kda_fwd"))
sys.path.insert(0, str(ROOT / "tests"))
from executor_chunk_kda_fwd import _PreparedInputs, _reference_impl, _gate_cumsum  # noqa: E402
from kda_mixed_tolerance import comparator  # noqa: E402

torch.set_num_threads(4)
T, H, K, V, CH = 16384, 4, 128, 128, 32
SCALE = 128 ** -0.5


def bf16(x):
    return x.to(torch.bfloat16).to(torch.float32)


def build_inputs():
    torch.manual_seed(20261201)
    shape = (1, T, H, K)
    def rand(shape, scale=1.0, bias=0.0, dtype=torch.float32):
        return (torch.randn(shape) * scale + bias).to(dtype)
    q = rand(shape, .05, dtype=torch.bfloat16)
    k = rand(shape, .05, dtype=torch.bfloat16)
    v = rand(shape, .05, dtype=torch.bfloat16)
    g = rand(shape, 1.25)
    beta = rand((1, T, H), .35, 1.5)
    alog = rand((H,), .12)
    dt = rand((H * 128,), 1.65, -3.0)
    return q, k, v, g, beta, alog, dt


def gate_cumsum(g, alog, dt):
    """Chunk-local cumulative gate in log2 units, matching the reference gate."""
    eig = torch.exp(alog)                                   # A_log -> eigenvalue
    raw = g + dt.view(1, 1, H, 1)                           # (1,T,H,K)
    act = -5.0 / (1.0 + torch.exp(-eig.view(1, 1, -1).expand(1, 1, H) * raw).clamp(max=60))
    # per (token, head, channel) increment; cumulative within each chunk of 32
    out = torch.empty_like(act)
    n = T // CH
    for c in range(n):
        out[:, c * CH:(c + 1) * CH] = act[:, c * CH:(c + 1) * CH].cumsum(dim=1)
    return out / math.log(2.0)                              # natural-log -> log2 units


def simulate(q, k, v, gc, beta, mode):
    state = torch.zeros(H, K, V)                            # FP32 authoritative state
    state_bf = bf16(state)
    state_prev_bf = state_bf
    delta_prev = torch.zeros(H, K, V)
    gamma_prev = torch.ones(H, K)
    out = torch.zeros(1, T, H, V)
    n = T // CH
    for c in range(n):
        s, e = c * CH, (c + 1) * CH
        qb = q[0, s:e].permute(1, 0, 2).float()             # (H,32,K)
        kb = k[0, s:e].permute(1, 0, 2).float()
        vb = v[0, s:e].permute(1, 0, 2).float()
        bb = torch.sigmoid(beta[0, s:e].transpose(0, 1).float())
        gb = gc[0, s:e].permute(1, 0, 2)                    # (H,32,K) log2 units
        eps = 1e-6
        qn = qb * torch.rsqrt(qb.square().sum(-1, keepdim=True) + eps)
        kn = kb * torch.rsqrt(kb.square().sum(-1, keepdim=True) + eps)
        last = gb[:, -1]
        gamma = torch.exp2(last)                            # (H,K)
        anchor = last * 0.5
        exp_c = torch.exp2(gb - anchor.unsqueeze(1))
        qScore = bf16(qn * exp_c * SCALE)                    # (H,32,K)
        kScoreP = bf16(kn * exp_c)
        kScoreM = bf16(kn * torch.exp2(anchor.unsqueeze(1) - gb))
        qPlus = bf16(qn * torch.exp2(gb) * SCALE)
        kPlus = bf16(kn * torch.exp2(gb))
        kRes = bf16(kn * torch.exp2(last.unsqueeze(1) - gb))
        # causal scores (FP32 screening path, identical for both modes)
        idx = torch.arange(CH)
        tril = idx.unsqueeze(0) >= idx.unsqueeze(1)
        qk = torch.einsum("hik,hjk->hij", qScore, kScoreP)
        kk = torch.einsum("hik,hjk->hij", kScoreM, kScoreP)
        qk = qk * tril
        kk = kk * tril
        lhs = kk * bb.unsqueeze(-1)
        eye = torch.eye(CH)
        inv = torch.linalg.solve_triangular(lhs + eye, eye.expand(H, -1, -1), upper=False)
        Minv = bf16(inv)
        # --- the only difference ---
        if mode == "old":
            D = torch.einsum("hik,hkv->hiv", kPlus, state_bf)
        else:
            D = (torch.einsum("hik,hkv->hiv", bf16(kPlus * gamma_prev.unsqueeze(1)), state_prev_bf)
                 + torch.einsum("hik,hkv->hiv", kPlus, bf16(delta_prev)))
        ccorr = bf16(bb.unsqueeze(-1) * (vb - D))
        Y = bf16(torch.einsum("hij,hjv->hiv", Minv, ccorr))
        delta = torch.einsum("hik,hiv->hkv", kRes, Y)        # FP32
        E = torch.einsum("hik,hkv->hiv", qPlus, state_bf)
        O = bf16(E + torch.einsum("hij,hjv->hiv", qk, Y))
        out[0, s:e] = O.permute(1, 0, 2)
        state_prev_bf = state_bf
        state = gamma.unsqueeze(-1) * state + delta
        state_bf = bf16(state)
        delta_prev = delta
        gamma_prev = gamma
    return out.to(torch.bfloat16)


def main():
    q, k, v, g, beta, alog, dt = build_inputs()
    spec = dict(layout="BSND", T=T, HV=H, K=K, chunk_size=32, scale=SCALE,
                safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
                use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
                epsilon=1e-6, output_final_state=True, disable_recompute=False,
                return_intermediate_states=False, state_v_first=False)
    prepared = _PreparedInputs(q=q.double(), k=k.double(), v=v.double(), g=g.double(),
                               beta=beta.double(), A_log=alog.double(), dt_bias=dt.double(),
                               initial_state=None, cu_seqlens=None, chunk_indices=None,
                               seed=20261201)
    expected = _reference_impl(prepared, spec)[0]
    gc = _gate_cumsum(prepared, spec).float()          # (1,T,H,K) in log2 units, from the golden gate
    compare, rule = comparator(ROOT / "tests/atk/chunk_kda_fwd/atk_chunk_kda_fwd.json")
    results = {}
    outs = {}
    for mode in ("old", "new"):
        got = simulate(q, k, v, gc, beta, mode)
        outs[mode] = got
        r = compare(got, expected, "attn_out")
        results[mode] = dict(result=bool(r["result"]), max_abs_diff=r["max_abs_diff"],
                             error_balance=r["error_balance"])
        print(mode, json.dumps(results[mode]), flush=True)
    old_out, new_out = outs["old"], outs["new"]
    d = (new_out.float() - old_out.float()).abs()
    print("old-vs-new: max_abs=%.3e  mean_abs=%.3e  bf16_identical_frac=%.6f" % (
        float(d.max()), float(d.mean()),
        float((new_out.view(torch.int16) == old_out.view(torch.int16)).float().mean())))
    print(json.dumps({"gate_pass": results["new"]["result"] and results["old"]["result"],
                      "detail": results}))


if __name__ == "__main__":
    main()
