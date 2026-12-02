"""Fixed A3 C32 output against the repository's FP64 reference equations.

This prints diagnostic errors, not an ATK mixed_tolerance_bm pass/fail. The
same quantized CPU inputs are copied to the NPU DUT and promoted to FP64 for
the CPU reference. Varlen uses [0,T/8,3*T/8,T].
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import chunk_kda_fwd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heads", type=int, choices=(4, 8), required=True)
    parser.add_argument("--tokens", type=int, choices=(16384, 131072), required=True)
    parser.add_argument("--varlen", action="store_true")
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).parent / "atk" / "chunk_kda_fwd"))
    from executor_chunk_kda_fwd import _PreparedInputs, _reference_impl

    torch.npu.set_device(0)
    torch.manual_seed(args.seed)
    shape = (1, args.tokens, args.heads, 128)
    q = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    k = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    v = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    g = torch.randn(shape, dtype=torch.float32) * 1.25
    beta = torch.randn((1, args.tokens, args.heads), dtype=torch.float32) * 0.35 + 1.5
    a_log = torch.randn((args.heads,), dtype=torch.float32) * 0.12
    dt_bias = torch.randn((args.heads * 128,), dtype=torch.float32) * 1.65 - 3
    cu = [0, args.tokens // 8, 3 * args.tokens // 8, args.tokens] if args.varlen else None

    actual = chunk_kda_fwd(
        q.npu(), k.npu(), v.npu(), g.npu(), beta.npu(),
        1 / math.sqrt(128), 32, layout="BSND", initial_state=None,
        output_final_state=False, cu_seqlens=cu, chunk_indices=None,
        safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
        A_log=a_log.npu(), dt_bias=dt_bias.npu(), disable_recompute=False,
        return_intermediate_states=False, state_v_first=False,
        epsilon=1e-6, use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True, allow_neg_eigval=False,
        use_exp2=True,
    )[0]
    torch.npu.synchronize()
    actual = actual.cpu().float()
    print("c32_complete; starting_cpu_fp64", flush=True)

    inputs = _PreparedInputs(
        q=q.double(), k=k.double(), v=v.double(), g=g.double(),
        beta=beta.double(), A_log=a_log.double(), dt_bias=dt_bias.double(),
        initial_state=None, cu_seqlens=cu, chunk_indices=None, seed=args.seed,
    )
    spec = {
        "layout": "BSND", "T": args.tokens, "HV": args.heads, "K": 128,
        "chunk_size": 32, "scale": 1 / math.sqrt(128),
        "safe_gate": True, "lower_bound": -5.0,
        "use_gate_in_kernel": True, "use_qk_l2norm_in_kernel": True,
        "use_beta_sigmoid_in_kernel": True, "epsilon": 1e-6,
        "output_final_state": False, "disable_recompute": False,
        "return_intermediate_states": False, "state_v_first": False,
    }
    torch.set_num_threads(1)
    expected = _reference_impl(inputs, spec)[0].float()
    valid = torch.isfinite(actual) & torch.isfinite(expected)
    difference = actual[valid] - expected[valid]
    ref_rms = expected[valid].square().mean().sqrt().item()
    print(json.dumps({
        "soc": torch.npu.get_device_name(0), "heads": args.heads,
        "tokens": args.tokens, "cu_seqlens": cu, "seed": args.seed,
        "actual_nonfinite": int((~torch.isfinite(actual)).sum().item()),
        "expected_nonfinite": int((~torch.isfinite(expected)).sum().item()),
        "max_abs": difference.abs().max().item(),
        "rmse": difference.square().mean().sqrt().item(),
        "normalized_rmse": difference.square().mean().sqrt().item() / max(ref_rms, 1e-30),
        "reference_rms": ref_rms,
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
