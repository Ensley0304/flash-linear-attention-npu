"""Private KDA_PC_TRACE_SAFE build: verify attention output and read trace.

The diagnostic build uses the optional final_state allocation as independent
GM trace storage. Its contents are not a final state. Do not use this script
with a production wheel or include it in performance timing.
"""

import argparse
import json
import math
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import chunk_kda_fwd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, choices=(16384, 131072), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    heads = 4
    torch.npu.set_device(0)
    torch.manual_seed(args.seed)
    shape = (1, args.tokens, heads, 128)
    q = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    k = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    v = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    g = (torch.randn(shape, dtype=torch.float32) * 1.25).npu()
    beta = (torch.randn((1, args.tokens, heads), dtype=torch.float32) * 0.35 + 1.5).npu()
    a_log = (torch.randn((heads,), dtype=torch.float32) * 0.12).npu()
    dt_bias = (torch.randn((heads * 128,), dtype=torch.float32) * 1.65 - 3).npu()
    output, trace_tensor, *_ = chunk_kda_fwd(
        q, k, v, g, beta, 1 / math.sqrt(128), 32, layout="BSND",
        initial_state=None, output_final_state=True, cu_seqlens=None,
        chunk_indices=None, safe_gate=True, lower_bound=-5.0,
        use_gate_in_kernel=True, A_log=a_log, dt_bias=dt_bias,
        disable_recompute=False, return_intermediate_states=False,
        state_v_first=False, epsilon=1e-6, use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True, allow_neg_eigval=False,
        use_exp2=True,
    )
    torch.npu.synchronize()
    actual = output.cpu().contiguous()
    baseline = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["output"]
    if actual.shape != baseline.shape or actual.dtype != baseline.dtype:
        raise RuntimeError("attention output contract changed")
    mismatch = int((actual != baseline).sum())
    nonfinite = int((~torch.isfinite(actual.float())).sum())
    raw = trace_tensor.cpu().contiguous().view(torch.int64).flatten()
    records = []
    for group in range(16):
        for lane in range(3):
            values = raw[(group * 3 + lane) * 32:(group * 3 + lane + 1) * 32].tolist()
            magic = 0x50435443 if lane == 0 else 0x50435452
            if values[0] != magic:
                raise RuntimeError(f"missing trace group={group} lane={lane}: {values[0]:x}")
            records.append({"group": group, "lane": lane, "values": values})
    result = {"tokens": args.tokens, "seed": args.seed, "mismatch_count": mismatch,
              "nonfinite": nonfinite, "records": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"tokens": args.tokens, "mismatch_count": mismatch,
                      "nonfinite": nonfinite, "records": len(records)}), flush=True)
    if mismatch or nonfinite:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
