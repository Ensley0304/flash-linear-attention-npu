#!/usr/bin/env python3
"""Validate the record-ring byte layout using kernel invariants only."""
import sys
import numpy as np

KiB = 1024
RecordBytes = 180 * KiB
MetaBytes = 1 * KiB
Slots = 4
HeadBytes = Slots * (RecordBytes + MetaBytes)
P_KPLUS = 32 * KiB
MA, CCORR, SCORE, D, DELTA, STATE = 48 * KiB, 52 * KiB, 60 * KiB, 68 * KiB, 84 * KiB, 148 * KiB


def f32(b):
    return np.frombuffer(b.tobytes(), dtype="<f4")


def bf2f(b):
    u16 = np.frombuffer(b.tobytes(), dtype="<u2")
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def main():
    ring = np.asarray(np.load(sys.argv[1], mmap_mode="r")).reshape(-1)
    heads = int(sys.argv[2])
    quartet = len(sys.argv) > 3 and sys.argv[3] == "quartet"
    h = 0
    base = h * HeadBytes
    print("ring bytes", len(ring), "expected >= ", heads * HeadBytes)
    for s in range(Slots):
        rec = ring[base + s * RecordBytes: base + (s + 1) * RecordBytes]
        meta = ring[base + Slots * RecordBytes + s * MetaBytes:
                    base + Slots * RecordBytes + (s + 1) * MetaBytes]
        betas = f32(meta[0:128])
        gamma = f32(meta[128:128 + 512])
        kplus = bf2f(rec[P_KPLUS:P_KPLUS + 8 * KiB])
        state = bf2f(rec[STATE:STATE + 32 * KiB]) if not quartet else None
        delta = f32(rec[DELTA:DELTA + 64 * KiB]) if not quartet else None
        d = f32(rec[D:D + 16 * KiB]) if not quartet else None
        def rng(x, name):
            if x is None:
                print("   %-8s (n/a)" % name); return
            fin = np.isfinite(x)
            print("   %-8s n=%5d finite=%5d min=%+.4e max=%+.4e rms=%.4e" % (
                name, x.size, int(fin.sum()), float(np.nanmin(x)), float(np.nanmax(x)),
                float(np.sqrt(np.nanmean(x.astype(np.float64) ** 2)))))
        print("slot", s)
        rng(betas, "betas"); rng(gamma, "gamma"); rng(kplus, "kplus")
        rng(state, "state"); rng(delta, "delta"); rng(d, "D")
        ma = f32(rec[MA:MA + 4 * KiB])
        rng(ma, "MA")
        corr = bf2f(rec[CCORR:CCORR + 8 * KiB])
        rng(corr, "Ccorr")

    if not quartet:
        print("\nstate recursion check: State(s) ?= gamma(s) * State(s-1) + Delta(s)")
        for s in range(Slots):
            prev = (s - 1) % Slots
            cur = ring[base + s * RecordBytes: base + (s + 1) * RecordBytes]
            prv = ring[base + prev * RecordBytes: base + (prev + 1) * RecordBytes]
            meta = ring[base + Slots * RecordBytes + s * MetaBytes:
                        base + Slots * RecordBytes + (s + 1) * MetaBytes]
            g = f32(meta[128:128 + 512])
            st_cur = bf2f(cur[STATE:STATE + 32 * KiB]).reshape(128, 128)
            st_prv = bf2f(prv[STATE:STATE + 32 * KiB]).reshape(128, 128)
            dl_prv = f32(prv[DELTA:DELTA + 64 * KiB]).reshape(128, 128)
            lhs = st_cur.astype(np.float64)
            rhs = g.astype(np.float64)[:, None] * st_prv.astype(np.float64) + dl_prv.astype(np.float64)
            rel = float(np.abs(lhs - rhs).max() / (np.sqrt((lhs ** 2).mean()) + 1e-30))
            print("  slot %d <- %d  rel=%.4e" % (s, prev, rel))


if __name__ == "__main__":
    main()
