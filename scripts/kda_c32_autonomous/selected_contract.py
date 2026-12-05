"""Fixed private FULL launch contract copied from the validated G5 harness.

Pure standard-library helpers: importing this file does not initialize an NPU.
"""
import json
from pathlib import Path
import struct

# Mirror of chunk_kda_fwd_32_layout.h offsets that the harness needs. Keep these
# in step with the C++ constants; both are asserted below where possible.
RECORD_BYTES = 244 * 1024
METADATA_BYTES = 1024
PC_SLOTS = 4
STATE_OFFSET = 148 * 1024
DELTA_OFFSET = 84 * 1024
DELTA_BF16_OFFSET = 180 * 1024
STATESCALED_OFFSET = 212 * 1024
HEAD_BYTES = PC_SLOTS * (RECORD_BYTES + METADATA_BYTES)

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "docs/kda-c32-autonomous/cases.json"


def read_cases(path=CASES):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    # dbg-* cases exist for minimal repros and are never part of the acceptance set.
    assert len([c for c in data["cases"] if not c["id"].startswith("dbg-")]) == 8
    return data


def build_options(case):
    config = case["config"]
    plain, g3 = config.rsplit("_", 1)
    route, kind = plain.rsplit("_", 1)
    assert route in ("old", "g", "gl", "dgl", "l")
    options = {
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
        "KDA_C32_LAG_OUTPUT": False,
        "KDA_C32_FAST_CONSUMER": False,
    }
    # Explicit per-case overrides (the receipt's defines stay authoritative).
    for field, name in (("early_gamma", "KDA_EARLY_GAMMA"),
                        ("qk_batch", "KDA_C32_PREPARE_QK_BATCH"),
                        ("qk_batch", "KDA_C32_FACTOR_SUB_BATCH"),
                        ("independent_y_inputs", "KDA_C32_INDEPENDENT_Y_INPUTS"),
                        ("lag_output", "KDA_C32_LAG_OUTPUT"),
                        ("fast_consumer", "KDA_C32_FAST_CONSUMER")):
        if field in case:
            options[name] = bool(case[field])
    return options


def tiling_words(case, *, initial=False, export_state=True):
    t, h = case["tokens"], case["heads"]
    assert h in (4, 8) and t > 0 and t % 32 == 0
    assert not (initial and case["quartet"]), "legacy quartet nonzero init is unsupported"
    cu = [0, t // 8, 3 * t // 8, t] if case["varlen"] else [0, t]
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
    workspace = (pairs * HEAD_BYTES + 128 +
                 (9 * 32 + 16 * 128) * blocks * 2)
    return words, cu, blocks, workspace
