# P/C V128 S4 beta batch, 2026-12-03

## One changed stage

Baseline is the committed `935e45e0` quartet factor-prefetch route.
The exact H4 dense quartet still uses `CorrectValues16Batch64`.
The six ordinary P/C routes (H8 dense and H4/H8 three-segment varlen)
previously used `CorrectValues16`: 16 scalar `beta.GetValue` calls and
16 row `Muls` calls per AIV half chunk. The candidate applies the
already verified broadcast-and-strided-multiply pattern to 16x128:
one `Brcb` of 16 FP32 beta scalars, then two 64-column `Mul` calls with
FP32 row stride 16 blocks and beta stride one block. The two calls
touch disjoint column halves. It keeps `FP32(V)-D`, FP32 beta multiply,
and the same BF16 RINT cast at Ccorr. No factor, solve, state, epoch,
FREE, task, launch, tiling, or public route changes.

## Lifetime and UB layout

On a consumer AIV, `CubeReady1` makes D available; the caller loads D
and 16 V rows into UB. `CorrectValues16Batch128` retains the original
`MTE2_S` and `MTE2_V` waits before reading D, V, or beta. `PIPE_V`
separates cast, subtract/broadcast, multiplies, and BF16 cast. The
caller retains `V_MTE3` before writing Ccorr and `MTE3_S` before
publishing corrected values. S4 still finishes before the existing
VecReady1/FREE sequence; no release is moved.

For Columns128 the disjoint S4 UB extents relative to `WorkUb=44 KiB`
are D `[0,8) KiB`, FP32 work `[8,16)`, BF16 Ccorr `[16,20)`, and
FP32 rowScale `[20,20.5)`. V is at UB `[32,36) KiB`, metadata at
`[40,44) KiB`. The quartet Columns64 retains its old rowScale
`WorkUb+[12,12.5) KiB`; its work ends at `WorkUb+12 KiB`. The wider
batch adds no UB allocation beyond the existing 180 KiB. S7 uses
Work UB only after S4 completes. The producer S0/S2 Work scratch is
on different AIV groups, so there is no same-core overlap.

## Build, precision, and artifact identity

The candidate was built from `935e45e0` plus only the two kernel-file
changes shown in this branch. Private `chenlinxin@179.166.1.3` has an
Ascend910B3, CANN 9.2.0, and 256 build cores; `build.sh --pkg
--soc=ascend910b --vendor_name=fla_npu --ops=chunk_kda_fwd_fused,
chunk_kda_fwd_prepare,chunk_kda_fwd,chunk_kda_fwd_finalize -j256`
completed. The wheel was packaged from that `.run` with
`FLA_NPU_OVERLAY_OPS=npu_chunk_kda_fwd`; without this export filter,
the first packaging attempt advertised unbuilt unrelated operators
and was rejected by the private overlay installer before any NPU test.
The final candidate wheel SHA256 is
`39fcec18a5ad6030df1105b84608c05b4ec1dee86cec4d18ba0629502f2d0795`.
Its two Ascend910B3 fused objects, verified again inside the active
private OPP, are
`021ecd89b63c23ccc3464608a074089a23c9bb420a0ada8966c59b1dd29c4ced`
and `9b232a7ee6f4e8e043f480eaee1b0c492b6b16c388a2d2d977180bba51edc87b`.

An exact `935e45e0` baseline was compiled separately with the same
CANN, operator list, and `-j256`. Its PC header was checked against
the committed Git blob before build, avoiding the other route's
uncommitted PIPE_ALL changes. Baseline wheel SHA256 is
`52177a830c6cff367c64cc168940f358de536db03640c0e8528669a8818ad164`;
its fused objects are
`c954a21f471326bd0d062f967e6078d60dec226c6be6168a515205d8a0a1c13d`
and `b3e4104fb9fc16c7c49f2b83d050c729972095bf6e2bbc881e54effa170c7b3a`.

Both wheels passed all eight same-input Python checkpoint cases
bitwise against the earlier FP64-validated wheel, with mismatch and
nonfinite counts zero. The candidate does one multiply per element
in the original order and keeps the same BF16 rounding boundary.
Evidence: `pc-v128-s4-beta-batch-{checkpoint-all8,
baseline-checkpoint-all8}.json`. No ATK was run, per the task rule.

## Complete-call A2 measurement

All runs used healthy physical card 6, chip 0, Ascend910B3, CANN 9.3.0
on `wys@179.183.2.2`. The profiler checked the chip before and after
every case. Each route used one warmup and two measured calls; the
values below are median task durations in microseconds. C64 is the
sum of Prepare, FwdH, and Finalize (three launches); P/C is one fused
launch. The A/B/A order was candidate, exact baseline, candidate
repeat, with the wheel and installed fused-object hashes checked for
each install. H4 dense keeps the quartet Batch64 path and is a drift
control. Source summaries retain every repetition and BlockNum:
`pc-v128-s4-beta-batch-msprof-card6-{candidate,baseline,repeat}-summary.json`.

| Case | C64 full | Baseline P/C | V128 batch | Batch repeat | C64 / batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| H4 T16K dense, unchanged | 2234.7 | 2253.7 | 2256.1 | 2250.1 | 0.991 |
| H4 T128K dense, unchanged | 19005.9 | 17885.3 | 17857.5 | 17879.8 | 1.064 |
| H8 T16K dense | 2954.7 | 2918.2 | 2869.5 | 2869.0 | 1.030 |
| H8 T128K dense | 23391.5 | 23180.4 | 22811.7 | 22855.0 | 1.025 |
| H4 T16K varlen | 1910.0 | 1795.1 | 1790.4 | 1780.4 | 1.067 |
| H4 T128K varlen | 16322.8 | 14412.7 | 14146.5 | 14195.5 | 1.154 |
| H8 T16K varlen | 2701.7 | 2538.7 | 2527.6 | 2507.7 | 1.069 |
| H8 T128K varlen | 21807.4 | 20288.5 | 20054.2 | 20055.8 | 1.087 |

The four longer changed cases improved against the baseline in both
candidate rounds: H8 dense by about 1.4–1.7%, H4 long varlen by
1.5–1.9%, and H8 long varlen by about 1.2%. The two short varlen
differences were smaller (0.3–1.2%) and remain close to measurement
variation. The unchanged H4 dense timings agree within 0.2%.
This supports retaining the 33-line kernel diff as a small, isolated
P/C improvement, without claiming the short-varlen gains are proven.
None of the eight C64 ratios reaches 1.8; the maximum here is 1.154.
The public fallback, default route, and C64/CP kernels are unchanged.
