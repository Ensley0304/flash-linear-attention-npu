"""Compare fixed C32 outputs against a captured, FP64-checked wheel.

Capture and comparison use identical CPU-generated inputs. Exact BF16 output
equality transfers the checkpoint's FP64 result to the candidate; differences
are reported for follow-up FP64 comparison, not silently accepted.
"""

import argparse
import json
import math
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import chunk_kda_fwd


def run_case(heads: int, tokens: int, varlen: bool, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    shape = (1, tokens, heads, 128)
    q = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    k = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    v = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    g = (torch.randn(shape, dtype=torch.float32) * 1.25).npu()
    beta = (torch.randn((1, tokens, heads), dtype=torch.float32) * 0.35 + 1.5).npu()
    a_log = (torch.randn((heads,), dtype=torch.float32) * 0.12).npu()
    dt_bias = (torch.randn((heads * 128,), dtype=torch.float32) * 1.65 - 3).npu()
    cu = [0, tokens // 8, 3 * tokens // 8, tokens] if varlen else None
    output = chunk_kda_fwd(
        q, k, v, g, beta, 1 / math.sqrt(128), 32, layout="BSND",
        initial_state=None, output_final_state=False, cu_seqlens=cu,
        chunk_indices=None, safe_gate=True, lower_bound=-5.0,
        use_gate_in_kernel=True, A_log=a_log, dt_bias=dt_bias,
        disable_recompute=False, return_intermediate_states=False,
        state_v_first=False, epsilon=1e-6, use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True, allow_neg_eigval=False,
        use_exp2=True,
    )[0]
    torch.npu.synchronize()
    return output.cpu().contiguous()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("capture", "compare"), required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--wheel-sha256", required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    torch.npu.set_device(0)
    args.directory.mkdir(parents=True, exist_ok=True)
    results = []
    for varlen in (False, True):
        for heads in (4, 8):
            for tokens in (16384, 131072):
                name = f"h{heads}_t{tokens}_{'varlen' if varlen else 'dense'}"
                path = args.directory / f"{name}.pt"
                actual = run_case(heads, tokens, varlen, args.seed)
                row = {"case": name, "seed": args.seed,
                       "cu_seqlens": ([0, tokens // 8, 3 * tokens // 8, tokens]
                                      if varlen else None),
                       "wheel_sha256": args.wheel_sha256,
                       "nonfinite": int((~torch.isfinite(actual.float())).sum())}
                if args.mode == "capture":
                    torch.save({"output": actual, "seed": args.seed,
                                "cu_seqlens": row["cu_seqlens"],
                                "wheel_sha256": args.wheel_sha256}, path)
                    row["saved"] = str(path)
                else:
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    if saved["seed"] != args.seed or saved["cu_seqlens"] != row["cu_seqlens"]:
                        raise ValueError(f"checkpoint inputs differ: {name}")
                    baseline = saved["output"]
                    if baseline.shape != actual.shape or baseline.dtype != actual.dtype:
                        raise ValueError(f"checkpoint output contract differs: {name}")
                    diff = actual.float() - baseline.float()
                    row.update({"baseline_wheel_sha256": saved["wheel_sha256"],
                                "bitwise_equal": bool(torch.equal(actual, baseline)),
                                "mismatch_count": int((actual != baseline).sum()),
                                "max_abs": float(diff.abs().max()),
                                "rmse": float(diff.square().mean().sqrt())})
                results.append(row)
                print(json.dumps(row, sort_keys=True), flush=True)
    summary = args.directory / f"{args.mode}_{args.wheel_sha256[:8]}.json"
    summary.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")


if __name__ == "__main__":
    main()
