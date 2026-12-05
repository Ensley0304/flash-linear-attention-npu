#!/usr/bin/env python3
"""Pin the record-ring slot association by testing every plausible pairing."""
import sys
import numpy as np

KiB = 1024
RecordBytes = 180 * KiB
MetaBytes = 1 * KiB
Slots = 4
HeadBytes = Slots * (RecordBytes + MetaBytes)
P_KPLUS = 32 * KiB
D, DELTA, STATE = 68 * KiB, 84 * KiB, 148 * KiB


def f32(b):
    return np.frombuffer(b.tobytes(), dtype="<f4")


def bf2f(b):
    u16 = np.frombuffer(b.tobytes(), dtype="<u2")
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def main():
    ring = np.asarray(np.load(sys.argv[1], mmap_mode="r")).reshape(-1)
    heads = int(sys.argv[2])
    base = 0
    slots = []
    for s in range(Slots):
        rec = ring[base + s * RecordBytes: base + (s + 1) * RecordBytes]
        meta = ring[base + Slots * RecordBytes + s * MetaBytes:
                    base + Slots * RecordBytes + (s + 1) * MetaBytes]
        slots.append(dict(
            kplus=bf2f(rec[P_KPLUS:P_KPLUS + 8 * KiB]).reshape(32, 128),
            gamma=f32(meta[128:128 + 512]),
            d=f32(rec[D:D + 16 * KiB]).reshape(32, 128),
            delta=f32(rec[DELTA:DELTA + 64 * KiB]).reshape(128, 128),
            state=bf2f(rec[STATE:STATE + 32 * KiB]).reshape(128, 128)))
    print("heads=%d (using head 0)" % heads)

    print("\nstate recursion candidates (relative max residual):")
    for name, gf, dsrc in (("gamma(s)*State(s-1)+Delta(s)", lambda s: slots[s]["gamma"], "cur"),
                           ("gamma(s)*State(s-1)+Delta(s-1)", lambda s: slots[s]["gamma"], "prev"),
                           ("gamma(s-1)*State(s-1)+Delta(s)", lambda s: slots[(s - 1) % Slots]["gamma"], "cur"),
                           ("gamma(s-1)*State(s-1)+Delta(s-1)", lambda s: slots[(s - 1) % Slots]["gamma"], "prev")):
        rels = []
        for s in range(Slots):
            prev = (s - 1) % Slots
            g = gf(s).astype(np.float64)
            rhs = g[:, None] * slots[prev]["state"].astype(np.float64)
            rhs = rhs + (slots[s]["delta"] if dsrc == "cur" else slots[prev]["delta"]).astype(np.float64)
            lhs = slots[s]["state"].astype(np.float64)
            rels.append(float(np.abs(lhs - rhs).max() / (np.sqrt((lhs ** 2).mean()) + 1e-30)))
        print("  %-34s %s" % (name, ["%.2e" % r for r in rels]))

    print("\nD candidates (relative max residual vs recorded D(s) and D(s-1)):")
    for dslot in ("s", "s-1"):
        for sslot in ("s", "s-1"):
            rels = []
            for s in range(Slots):
                ds = slots[s] if dslot == "s" else slots[(s - 1) % Slots]
                ss = slots[s] if sslot == "s" else slots[(s - 1) % Slots]
                rec = slots[(int(dslot == "s-1") * (s - 1)) % Slots]
                got = ds["kplus"].astype(np.float64) @ ss["state"].astype(np.float64)
                ref = slots[s]["d"].astype(np.float64) if dslot == "s" else slots[(s - 1) % Slots]["d"].astype(np.float64)
                rels.append(float(np.abs(got - ref).max() / (np.sqrt((ref ** 2).mean()) + 1e-30)))
            print("  D(%s)=Kplus(%s)@State(%s)  %s" % (dslot, dslot, sslot, ["%.2e" % r for r in rels]))


if __name__ == "__main__":
    main()
