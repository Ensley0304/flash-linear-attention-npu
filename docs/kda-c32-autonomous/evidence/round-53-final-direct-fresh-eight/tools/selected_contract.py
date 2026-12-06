"""Fixed private FULL launch contract copied from the validated G5 harness.

Pure standard-library helpers: importing this file does not initialize an NPU.
"""
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "docs/kda-c32-autonomous/cases.json"


def read_cases(path=CASES):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert len(data["cases"]) == 8
    return data


def build_options(case):
    config = case["config"]
    plain, g3 = config.rsplit("_", 1)
    route, kind = plain.rsplit("_", 1)
    assert route in ("old", "g", "gl", "dgl", "l")
    return {
        "KDA_C32_PREPARE_QK_BATCH": kind == "ab",
        "KDA_C32_FACTOR_SUB_BATCH": kind == "ab",
        "KDA_C32_INDEPENDENT_Y_INPUTS": g3 == "on",
        "KDA_C32_SCORE_ORDER": case["g4_order"],
        "KDA_C32_NEXT_INPUT_POLICY": case["policy"],
        "KDA_C32_BULK_COPY": route != "old",
        "KDA_C32_SLOT_PIPELINE": case["slots"],
        "KDA_D_BRIDGE_BF16": "d" in route and route != "old",
        "KDA_EARLY_GAMMA": "g" in route,
        "KDA_DELTA_BRIDGE_BF16": "l" in route and route != "old",
        "KDA_REPLAY_SYNC_BASE": 1,
    }


def tiling_words(case, *, initial=False, export_state=True, cu_override=None):
    t, h = case["tokens"], case["heads"]
    assert h in (4, 8) and t > 0 and t % 32 == 0
    assert not (initial and case["quartet"]), "legacy quartet nonzero init is unsupported"
    cu = list(cu_override) if cu_override is not None else [0, t // 8, 3 * t // 8, t] if case["varlen"] else [0, t]
    assert cu[0]==0 and cu[-1]==t and all(a<b for a,b in zip(cu,cu[1:]))
    assert cu_override is None or case['varlen'], 'custom cu is an explicit varlen diagnostic only'
    assert all(x % 32 == 0 for x in cu)
    pairs = (8 if h == 4 else 10) if case["varlen"] else h
    blocks = 4 * h if case["quartet"] else 2 * pairs

    def bits(x):
        return struct.unpack("I", struct.pack("f", x))[0]

    flags = 3 | 4 | 16 | 64 | (8 if case["varlen"] else 0)
    if case["quartet"]:
        flags |= 128 | 4096
    words = [t // 32, bits(128 ** -0.5) >> 16, bits(-5.0), h, t,
             int(initial), int(export_state), 1, (len(cu) - 1) * h, h,
             blocks, 1, 1, bits(1e-6), flags]
    words += cu + [0] * (1025 - len(cu))
    workspace = pairs * 4 * 181 * 1024 + 128 + (9 * 32 + 12 * 128) * blocks * 2
    return words, cu, blocks, workspace
