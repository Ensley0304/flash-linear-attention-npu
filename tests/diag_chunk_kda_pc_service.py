"""Read diagnostic-only P/C tick counters from an output-corrupting wheel.

The wheel must define KDA_PC_TRACE in chunk_kda_fwd_32_pc.h. Results from
this script are never a precision or production performance verdict.
"""

import argparse
import json
import math

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import chunk_kda_fwd


FIELDS = (
    "magic", "total", "chunks", "prepare", "lookahead", "free_wait",
    "score_wait", "solve", "factor_wait", "d_wait", "correct",
    "solve_wait", "delta_wait", "update", "seq_written", "pair_written",
    "s7_delta_enqueue", "s7_compute", "s7_store", "s7_notify",
    "s7_state_publish", "s7_free_publish",
)
MAGIC = 0x50435452
CUBE_FIELDS = (
    "magic", "total", "chunks", "factor_wait", "score", "s3", "s8a",
    "ma_wait", "s5_to_s8b", "state_wait", "seq_written", "pair_written",
    "s8b",
)
CUBE_MAGIC = 0x50435443


def tasks(heads: int, varlen: bool):
    if not varlen:
        return [[(0, head)] for head in range(heads)]
    if heads == 4:
        return [[(2, pair)] if pair < 4 else
                [(0, pair - 4), (1, pair - 4)] for pair in range(8)]
    result = []
    for pair in range(10):
        if pair < 4:
            result.append([(2, pair), (1, pair)])
        elif pair < 8:
            result.append([(2, pair), (0, pair)])
        else:
            base = 0 if pair == 8 else 2
            result.append([(1, 4 + base), (1, 5 + base),
                           (0, base), (0, base + 1)])
    return result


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
    torch.npu.synchronize()
    raw = out.cpu().contiguous().view(torch.int64).reshape(args.tokens, args.heads, 32)
    records = []
    cube_records = []
    for pair, pair_tasks in enumerate(tasks(args.heads, args.varlen)):
        for seq, head in pair_tasks:
            for role in range(2):
                for lane in range(2):
                    values = raw[cu[seq] + 2 * role + lane, head, :len(FIELDS)].tolist()
                    row = dict(zip(FIELDS, values))
                    if row["magic"] != MAGIC or row["pair_written"] != pair or \
                            row["seq_written"] != seq:
                        raise RuntimeError(f"missing/colliding trace: pair={pair} "
                                           f"seq={seq} head={head} role={role} "
                                           f"lane={lane} row={row}")
                    row.update(pair=pair, seq=seq, head=head, role=role, lane=lane)
                    records.append(row)
            for role in range(2):
                values = raw[cu[seq] + 4 + role, head, :len(CUBE_FIELDS)].tolist()
                row = dict(zip(CUBE_FIELDS, values))
                if row["magic"] != CUBE_MAGIC or row["pair_written"] != pair or \
                        row["seq_written"] != seq:
                    raise RuntimeError(f"missing/colliding cube trace: pair={pair} "
                                       f"seq={seq} head={head} role={role} row={row}")
                row.update(pair=pair, seq=seq, head=head, role=role)
                cube_records.append(row)
    print(json.dumps({"soc": torch.npu.get_device_name(0),
                      "heads": args.heads, "tokens": args.tokens,
                      "cu_seqlens": cu if args.varlen else None,
                      "records": records,
                      "cube_records": cube_records}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
