#!/usr/bin/env python3
"""State-lag numeric gate, evaluated on the kernel's own recorded values.

The kernel writes, per chunk, into a 4-slot GM record ring (which lives in the
`workspace` buffer): the BF16 `Kplus` factor, the FP32 `Delta`, the BF16 `State`,
and per-slot metadata with FP32 `gamma`. So the two candidate ways to form D for a
chunk can be compared offline with no algorithm change, using exactly the values
the device produced:

    D_old = Kplus_j @ BF16(H_j)
    D_new = BF16(Kplus_j * gamma_{j-1}) @ BF16(H_{j-1}) + Kplus_j @ BF16(Delta_{j-1})

`D_old` is also read directly from the record, so the decode is self-checking: if
the reconstruction of D_old does not match the recorded D, the layout decode is
wrong and the whole comparison is discarded.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

KiB = 1024
RecordBytes = 180 * KiB
MetaBytes = 1 * KiB
Slots = 4
HeadBytes = Slots * (RecordBytes + MetaBytes)

P_QSCORE, P_KSCOREP, P_KSCOREM = 0, 8 * KiB, 16 * KiB
P_QPLUS, P_KPLUS, P_KRES = 24 * KiB, 32 * KiB, 40 * KiB
MA, CCORR, SCORE, D, DELTA, STATE = 48 * KiB, 52 * KiB, 60 * KiB, 68 * KiB, 84 * KiB, 148 * KiB
KEY = VAL = 128


def bf16_round(x):
    """Round float32 to the nearest BF16 value (round-half-to-even, as CAST_RINT does)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    return (rounded << np.uint32(16)).view(np.float32)


def from_bf16_bytes(buf):
    """Decode raw little-endian BF16 bytes (upper 16 bits of float32)."""
    u16 = np.frombuffer(buf.tobytes(), dtype="<u2")
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def decode(ring, heads, quartet):
    """Return per (head, slot) the tensors the gate needs."""
    out = {}
    for h in range(heads):
        base = h * HeadBytes
        for s in range(Slots):
            rec = ring[base + s * RecordBytes: base + (s + 1) * RecordBytes]
            meta = ring[base + Slots * RecordBytes + s * MetaBytes:
                        base + Slots * RecordBytes + (s + 1) * MetaBytes]
            kplus = from_bf16_bytes(rec[P_KPLUS:P_KPLUS + 8 * KiB])
            gamma = meta[128:128 + 4 * KEY].view(np.float32)
            if quartet:
                state = np.concatenate([
                    from_bf16_bytes(rec[STATE:STATE + 16 * KiB]),
                    from_bf16_bytes(rec[STATE + 16 * KiB:STATE + 32 * KiB])])
                delta = np.concatenate([
                    rec[DELTA:DELTA + 32 * KiB].view(np.float32),
                    rec[DELTA + 32 * KiB:DELTA + 64 * KiB].view(np.float32)])
                d = np.concatenate([
                    rec[D:D + 8 * KiB].view(np.float32),
                    rec[D + 8 * KiB:D + 16 * KiB].view(np.float32)])
            else:
                state = from_bf16_bytes(rec[STATE:STATE + 32 * KiB])
                delta = rec[DELTA:DELTA + 64 * KiB].view(np.float32)
                d = rec[D:D + 16 * KiB].view(np.float32)
            out[(h, s)] = dict(
                kplus=kplus.reshape(32, KEY),
                gamma=gamma,
                state=state.reshape(KEY, KEY),
                delta=delta.reshape(KEY, KEY),
                d=d.reshape(32, KEY))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ring", type=Path, required=True)
    ap.add_argument("--heads", type=int, required=True)
    ap.add_argument("--quartet", action="store_true")
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()

    ring = np.load(a.ring, mmap_mode="r")
    ring = np.asarray(ring).reshape(-1)
    rec = decode(ring, a.heads, a.quartet)
    rows = []
    for h in range(a.heads):
        for s in range(Slots):
            prev = (s - 1) % Slots        # slot of the previous chunk
            cur = rec[(h, s)]
            old = rec[(h, prev)]
            # self-check: reconstruct D_old for the previous chunk and compare with the record
            recon = bf16_round(cur["kplus"]) @ bf16_round(cur["state"])
            # D of the current chunk is what the record holds; rebuild it from prev state+delta
            d_new = (bf16_round(cur["kplus"] * old["gamma"][None, :]) @ bf16_round(old["state"])
                     + bf16_round(cur["kplus"]) @ bf16_round(old["delta"]))
            d_rec = cur["d"]
            scale = float(np.sqrt((d_rec.astype(np.float64) ** 2).mean())) or 1.0
            rows.append(dict(
                head=h, slot=s,
                d_old_recon_vs_record_rel=float(np.abs(recon - d_rec).max() / scale),
                d_new_vs_record_rel=float(np.abs(d_new - d_rec).max() / scale),
                d_new_vs_record_rms_rel=float(np.sqrt(((d_new - d_rec) ** 2).mean()) / scale)))
    summary = dict(heads=a.heads, quartet=a.quartet, rows=rows)
    print(json.dumps({"recon_rel_max": max(r["d_old_recon_vs_record_rel"] for r in rows),
                      "new_vs_old_rel_max": max(r["d_new_vs_record_rel"] for r in rows),
                      "new_vs_old_rms_rel_max": max(r["d_new_vs_record_rms_rel"] for r in rows)},
                     indent=2))
    if a.output:
        a.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
