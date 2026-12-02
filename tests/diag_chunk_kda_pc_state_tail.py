"""Read private, sparse P/C state trace stored beyond the logical output.

The diagnostic wheel must overallocate output backing storage and return a
logical view. This script never writes the model output or changes its shape.
"""

import argparse
import json
import math

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import chunk_kda_fwd


SAMPLE_CHUNKS = (128, 512, 1024, 2048)
TASK_WORDS = 1536 // 8
SAMPLE_WORDS = 384 // 8
RECORD_WORDS = 128 // 8


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heads", type=int, choices=(4, 8), required=True)
    parser.add_argument("--tokens", type=int, choices=(16384, 131072), required=True)
    parser.add_argument("--varlen", action="store_true")
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(20261201)
    shape = (1, args.tokens, args.heads, 128)
    q = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    k = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    v = (torch.randn(shape, dtype=torch.float32) * 0.05).to(torch.bfloat16).npu()
    g = (torch.randn(shape, dtype=torch.float32) * 1.25).npu()
    beta = (torch.randn((1, args.tokens, args.heads), dtype=torch.float32) * 0.35 + 1.5).npu()
    a_log = (torch.randn((args.heads,), dtype=torch.float32) * 0.12).npu()
    dt_bias = (torch.randn((args.heads * 128,), dtype=torch.float32) * 1.65 - 3).npu()
    cu = [0, args.tokens // 8, 3 * args.tokens // 8, args.tokens] \
        if args.varlen else [0, args.tokens]
    out = chunk_kda_fwd(
        q, k, v, g, beta, 1 / math.sqrt(128), 32,
        layout="BSND", initial_state=None, output_final_state=False,
        cu_seqlens=cu if args.varlen else None, chunk_indices=None,
        safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
        A_log=a_log, dt_bias=dt_bias, disable_recompute=False,
        return_intermediate_states=False, state_v_first=False,
        epsilon=1e-6, use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True, allow_neg_eigval=False,
        use_exp2=True,
    )[0]
    if tuple(out.shape) != shape or out._base is None:
        raise RuntimeError(f"missing logical view/backing tail: {out.shape}")
    base = out._base
    if base.shape[1] <= args.tokens:
        raise RuntimeError(f"no trace tail: {base.shape}")
    torch.npu.synchronize()
    tail = base[:, args.tokens:].contiguous().cpu().view(torch.int64).flatten()
    needed = (len(cu) - 1) * args.heads * TASK_WORDS
    if tail.numel() < needed:
        raise RuntimeError(f"trace tail too short: {tail.numel()} < {needed}")

    records = []
    for seq in range(len(cu) - 1):
        chunks = (cu[seq + 1] - cu[seq]) // 32
        for head in range(args.heads):
            task = seq * args.heads + head
            for sample, chunk in enumerate(SAMPLE_CHUNKS):
                if chunk >= chunks:
                    continue
                offset = task * TASK_WORDS + sample * SAMPLE_WORDS
                aic = tail[offset:offset + RECORD_WORDS].tolist()
                if aic[0] != 0x50435341 or aic[1] != chunk or aic[6:8] != [seq, head]:
                    raise RuntimeError(f"bad AIC trace task={task} chunk={chunk}: {aic}")
                vec = []
                for lane in range(2):
                    start = offset + (1 + lane) * RECORD_WORDS
                    row = tail[start:start + RECORD_WORDS].tolist()
                    if (row[0] != 0x50435356 or row[1] != chunk or
                            row[9:12] != [seq, head, lane]):
                        raise RuntimeError(f"bad AIV trace task={task} chunk={chunk} lane={lane}: {row}")
                    vec.append({
                        "lane": lane,
                        "delta_wait": row[3] - row[2],
                        "delta_enqueue": row[4] - row[3],
                        "update": row[5] - row[4],
                        "state_store": row[6] - row[5],
                        "before_publish": row[7] - row[6],
                        "publish": row[8] - row[7],
                        "raw": row[:12],
                    })
                records.append({
                    "seq": seq, "head": head, "chunk": chunk,
                    "aic_output": aic[3] - aic[2],
                    "aic_delta_publish": aic[4] - aic[3],
                    "aic_state_wait": aic[5] - aic[4],
                    "aic_raw": aic[:8], "aiv": vec,
                })
    print(json.dumps({"soc": torch.npu.get_device_name(0),
                      "heads": args.heads, "tokens": args.tokens,
                      "cu_seqlens": cu if args.varlen else None,
                      "tail_words": tail.numel(), "records": records},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
