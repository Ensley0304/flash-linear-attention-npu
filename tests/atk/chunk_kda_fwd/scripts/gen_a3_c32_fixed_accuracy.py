"""Derive fixed A3 C32 accuracy cases without changing ATK policy.

The output is a temporary ATK case file. The repository's existing executor
and mixed_tolerance_bm standard are reused verbatim.
"""

import argparse
import copy
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261201],
                        help="fixed independent seeds; default preserves the original eight cases")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("seeds must be distinct nonnegative integers")
    source = Path(__file__).resolve().parents[1] / "atk_chunk_kda_fwd.json"
    cases = json.loads(source.read_text(encoding="utf-8"))
    template = next(case for case in cases if case["id"] == 508)
    output = []
    for seed in args.seeds:
        for varlen in (False, True):
            for heads in (4, 8):
                for tokens in (16384, 131072):
                    case = copy.deepcopy(template)
                    case_id = len(output)
                    case["id"] = case_id
                    case["default_seed"] = seed
                    spec = json.loads(case["inputs"][2]["range_values"])
                    spec.update({
                        "B": 1, "H": heads, "HV": heads, "K": 128, "V": 128,
                        "T": tokens, "chunk_size": 32, "layout": "BSND",
                        "q_dtype": "bf16", "g_dtype": "fp32", "beta_dtype": "fp32",
                        "data_profile": "chunk32_fused", "route": "ascendc",
                        "soc": "ascend910_93", "seed": seed,
                        "cu_seqlens": (f"0,{tokens//8},{3*tokens//8},{tokens}"
                                        if varlen else None),
                        "initial_state": False, "output_final_state": False,
                        "state_v_first": False, "explicit_chunk_indices": False,
                        "return_intermediate_states": False,
                        "case_key": f"a3_c32_h{heads}_t{tokens}_{'varlen' if varlen else 'dense'}",
                        "shape_spec": f"B=1,H={heads},HV={heads},T={tokens},K=128,V=128",
                        "optional_spec": f"initial=False,final=False,varlen={varlen}",
                        "distribution": "three_segment" if varlen else "single",
                        "profile": "a3_c32_fixed", "tags": "accuracy,chunk32,a3,fixed",
                    })
                    spec.pop("chunk32_source_id", None)
                    case["inputs"][2]["range_values"] = json.dumps(spec, separators=(",", ":"))
                    output.append(case)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"wrote {len(output)} cases to {args.output}")


if __name__ == "__main__":
    main()
