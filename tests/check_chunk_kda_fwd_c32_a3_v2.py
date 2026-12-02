"""Same-input A3 C32/C64 diagnostic; C64 is not the FP64 accuracy oracle.

The target acceptance remains the repository's mixed_tolerance_bm CPU rule.
For explicit multi-segment varlen, keep the same total T and H and use
cu_seqlens=[0,T/8,3*T/8,T] (segment lengths T/8,T/4,5*T/8).
"""

import argparse
import json
import math
import statistics
import time

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import chunk_kda_fwd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heads", type=int, choices=(4, 8), required=True)
    parser.add_argument("--tokens", type=int, required=True,
                        help="debug length; acceptance remains T=16384 or 131072")
    parser.add_argument("--varlen", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--zero", action="store_true",
                        help="zero Q/K/V, fixed gate and beta for synchronization diagnosis")
    parser.add_argument("--fixed-gate", action="store_true")
    parser.add_argument("--final-state", action="store_true")
    parser.add_argument("--v-factor", type=float, default=1.0)
    parser.add_argument("--c32-first", action="store_true")
    args = parser.parse_args()
    if args.tokens <= 0 or args.tokens % 32:
        parser.error("tokens must be a positive multiple of 32")
    if args.varlen and args.tokens % 256:
        parser.error("three-segment varlen needs tokens divisible by 256")
    torch.npu.set_device(0)
    torch.manual_seed(args.seed)
    shape = (1, args.tokens, args.heads, 128)
    q = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    k = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    v = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    if args.v_factor != 1.0:
        v.mul_(args.v_factor)
    g = (torch.randn(shape, dtype=torch.float32) * 1.25).npu()
    beta = (torch.randn((1, args.tokens, args.heads), dtype=torch.float32) * 0.35 + 1.5).npu()
    a_log = (torch.randn((args.heads,), dtype=torch.float32) * 0.12).npu()
    dt_bias = (torch.randn((args.heads * 128,), dtype=torch.float32) * 1.65 - 3).npu()
    if args.zero:
        q.zero_(); k.zero_(); v.zero_()
    if args.zero or args.fixed_gate:
        g.zero_()
        beta.fill_(1.5); a_log.zero_(); dt_bias.fill_(-3)
    cu = [0, args.tokens // 8, 3 * args.tokens // 8, args.tokens] if args.varlen else None

    def forward(chunk: int):
        result = chunk_kda_fwd(
            q, k, v, g, beta, 1 / math.sqrt(128), chunk,
            layout="BSND", initial_state=None, output_final_state=args.final_state,
            cu_seqlens=cu, chunk_indices=None, safe_gate=True,
            lower_bound=-5.0, use_gate_in_kernel=True, A_log=a_log,
            dt_bias=dt_bias, disable_recompute=False,
            return_intermediate_states=False, state_v_first=False,
            epsilon=1e-6, use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True, allow_neg_eigval=False,
            use_exp2=True,
        )
        return result[0], result[1]

    if args.c32_first:
        c32, c32_state = forward(32)
        torch.npu.synchronize()
        print("c32_complete", flush=True)
        c64, c64_state = forward(64)
        torch.npu.synchronize()
        print("c64_complete", flush=True)
    else:
        c64, c64_state = forward(64)
        torch.npu.synchronize()
        print("c64_complete", flush=True)
        c32, c32_state = forward(32)
        torch.npu.synchronize()
        print("c32_complete", flush=True)
    def median_ms(chunk: int) -> float:
        for _ in range(args.warmup):
            forward(chunk)
        torch.npu.synchronize()
        samples = []
        for _ in range(args.repeat):
            start = time.perf_counter()
            forward(chunk)
            torch.npu.synchronize()
            samples.append((time.perf_counter() - start) * 1e3)
        return statistics.median(samples)

    c64_ms = median_ms(64)
    c32_ms = median_ms(32)
    c32f = c32.float()
    c64f = c64.float()
    diff = (c32f - c64f).abs()
    bad = ~torch.isfinite(c32f)
    bad_token = bad.reshape(args.tokens, args.heads, 128).any(dim=(1, 2))
    bad_index = torch.nonzero(bad_token, as_tuple=False)
    first_bad = int(bad_index[0].item()) if bad_index.numel() else None
    bad_per_head = bad.reshape(args.tokens, args.heads, 128).any(dim=2)
    first_bad_per_head = []
    for h in range(args.heads):
        hidx = torch.nonzero(bad_per_head[:, h], as_tuple=False)
        first_bad_per_head.append(int(hidx[0].item()) if hidx.numel() else None)
    finite = torch.isfinite(c32f)
    finite_abs_max = float(c32f[finite].abs().max().item()) if finite.any() else None
    samples = {}
    for chunk_index in (0, 1, 32, 128, 256, 384, 440, 444, 446, 447, 448, 449, 450, 451):
        start = chunk_index * 32
        if start >= args.tokens:
            continue
        value = c32f[0, start:start + 32]
        valid = torch.isfinite(value)
        samples[str(chunk_index)] = {
            "nonfinite": int((~valid).sum().item()),
            "finite_max_abs": float(value[valid].abs().max().item()) if valid.any() else None,
        }
    def state_summary(state):
        if state is None:
            return None
        s = state.float()
        return {"max_abs": float(s[torch.isfinite(s)].abs().max().item()),
                "nonfinite": int((~torch.isfinite(s)).sum().item()),
                "per_seq_max_abs": [float(x.abs().max().item()) for x in s]}
    rms = torch.sqrt((diff * diff).mean()).item()
    ref_rms = torch.sqrt((c64f * c64f).mean()).item()
    print(json.dumps({
        "soc": torch.npu.get_device_name(0), "heads": args.heads,
        "tokens": args.tokens, "varlen": args.varlen, "cu_seqlens": cu,
        "seed": args.seed,
        "zero": args.zero,
        "fixed_gate": args.fixed_gate,
        "v_factor": args.v_factor,
        "c32_first": args.c32_first,
        "c32_state": state_summary(c32_state),
        "c64_state": state_summary(c64_state),
        "chunk_samples": samples,
        "max_abs": diff.max().item(), "rmse": rms,
        "ref_rms": ref_rms, "normalized_rmse": rms / max(ref_rms, 1e-30),
        "nonfinite_c32": (~torch.isfinite(c32f)).sum().item(),
        "nonfinite_c64": (~torch.isfinite(c64f)).sum().item(),
        "first_nonfinite_token": first_bad,
        "first_nonfinite_token_per_head": first_bad_per_head,
        "finite_abs_max_c32": finite_abs_max,
        "full_call_c64_median_ms": c64_ms,
        "full_call_c32_median_ms": c32_ms,
        "c32_over_c64": c32_ms / c64_ms,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
