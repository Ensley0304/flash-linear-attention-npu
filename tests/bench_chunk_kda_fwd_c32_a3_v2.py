"""Fixed-shape full forward call for the A3 C64 baseline and C32 candidate.

Both chunk sizes use the same generated tensors. The printed wall clock time is
only a smoke signal; the acceptance metric is the sum of the three C64 kernel
Task Durations versus the single C32 fused kernel Task Duration in msprof.
"""

import argparse
import json
import math
import time

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import chunk_kda_fwd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heads", type=int, choices=(4, 8), required=True)
    parser.add_argument("--tokens", type=int, choices=(16384, 131072), required=True)
    parser.add_argument("--chunk-size", type=int, choices=(32, 64), required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--varlen", action="store_true",
                        help="packed BSND with cu=[0,T/8,3T/8,T]")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeat < 1:
        parser.error("warmup must be nonnegative and repeat must be positive")

    torch.npu.set_device(args.device)
    torch.manual_seed(20261201)
    shape = (1, args.tokens, args.heads, 128)
    q = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    k = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    v = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    g = (torch.randn(shape, dtype=torch.float32) * 1.25).npu()
    beta = (torch.randn((1, args.tokens, args.heads), dtype=torch.float32) * 0.35 + 1.5).npu()
    a_log = (torch.randn((args.heads,), dtype=torch.float32) * 0.12).npu()
    dt_bias = (torch.randn((args.heads * 128,), dtype=torch.float32) * 1.65 - 3).npu()
    cu = [0, args.tokens // 8, 3 * args.tokens // 8, args.tokens] if args.varlen else None

    def forward():
        return chunk_kda_fwd(
            q, k, v, g, beta, 1 / math.sqrt(128), args.chunk_size,
            layout="BSND", initial_state=None, output_final_state=False,
            cu_seqlens=cu, chunk_indices=None, safe_gate=True,
            lower_bound=-5.0, use_gate_in_kernel=True, A_log=a_log,
            dt_bias=dt_bias, disable_recompute=False,
            return_intermediate_states=False, state_v_first=False,
            epsilon=1e-6, use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True, allow_neg_eigval=False,
            use_exp2=True,
        )

    for _ in range(args.warmup):
        result = forward()
    torch.npu.synchronize()
    times_ms = []
    for _ in range(args.repeat):
        start = time.perf_counter()
        result = forward()
        torch.npu.synchronize()
        times_ms.append((time.perf_counter() - start) * 1000)
    assert result[0].shape == shape, result[0].shape
    print(json.dumps({
        "soc": torch.npu.get_device_name(args.device),
        "heads": args.heads, "tokens": args.tokens,
        "chunk_size": args.chunk_size, "warmup": args.warmup,
        "cu_seqlens": cu,
        "repeat": args.repeat, "wall_ms": times_ms,
        "output_shape": list(result[0].shape),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
