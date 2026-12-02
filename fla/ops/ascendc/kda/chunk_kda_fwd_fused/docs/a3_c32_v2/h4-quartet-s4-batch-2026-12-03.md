# H4 quartet S4 beta batch, 2026-12-03

## Dependency and resource change

Only the opt-in H4 dense 2P:2C quartet V64 consumer changes. S4 still computes
`Ccorr = BF16_RINT(beta * (FP32(V) - D))` for 16 token rows and 64 value
columns. The old path issued 16 `beta.GetValue(row)` scalar reads and 16
`Muls` calls. The new path uses `Brcb` to make 16 FP32 row blocks and one
strided `Mul` over the 16x64 work matrix. There is no new GM field, task,
flag, or release dependency. The existing `MTE2_V` wait precedes the input
read; `PIPE_V` orders the correction and its BF16 cast; the caller's
`V_MTE3` event still guards the corrected-value store.

The 512-byte `rowScale4` lives at `WorkUb + 12 KiB`. The V64 FP32 `work4`
ends at that address, and the BF16 `cOut` begins at `WorkUb + 16 KiB`.
Neither slot overlaps the S4 `dLocal` nor another live scratch region.
The V128 and all other routes keep `CorrectValues16` unchanged.

## Validation and performance

Private A2 build on `chenlinxin@179.166.1.3`, Ascend910B3, CANN 9.2.0,
used `-j256` (`nproc=256`). It generated fused object SHA256
`3d773c6b931e9ea93db95d6ee4543530ca21914d66a139a395bc225fb61311c8`.
Wheel SHA256 is
`c9eab20052ecbb4448d084c77e651819ecdc64404681536a5988c675ed8ccd6a`;
the active private OPP layer was `6731e2f906814c4aa90c85e5e553bac4`.
The candidate passed all eight Python checkpoint cases bitwise against the
previous FP64-validated wheel `7fdbcd13...`, with zero nonfinite outputs;
thus the original FP64 tolerance is preserved for these exact inputs.

Complete msprof ran on `wys@179.183.2.2`, physical NPU card 4 chip 0,
Ascend910B3, CANN 9.3.0 (20261021). The candidate object hash was verified
inside private OPP layer `ecb1b5fee2304ede9174c4336c94d8de`.
Each C32 call has one fused task; each C64 call has Prepare, FwdH,
Finalize. One warmup and two measured calls per route; the profiler checked
device exclusivity around each subprocess. Times below are task-duration
medians in microseconds, using the same seed and complete forward call.

| Case | C64 | S4 batch C32 | C64/C32 | C32 BlockNum |
| --- | ---: | ---: | ---: | ---: |
| H4 T16K dense | 2236.53 | 2373.75 | 0.94x | 16 |
| H4 T128K dense | 19013.71 | 18759.77 | 1.01x | 16 |
| H8 T16K dense | 2916.93 | 2938.08 | 0.99x | 16 |
| H8 T128K dense | 23492.42 | 23669.93 | 0.99x | 16 |
| H4 T16K varlen | 1914.53 | 1815.20 | 1.05x | 16 |
| H4 T128K varlen | 16366.30 | 14744.14 | 1.11x | 16 |
| H8 T16K varlen | 2756.71 | 2558.83 | 1.08x | 20 |
| H8 T128K varlen | 21845.97 | 20291.07 | 1.08x | 20 |

The H4 dense old/new comparison used an A/B/A sequence on that same card.
Old quartet wheel SHA256 `cf26d418...` and fused object `28a38a65...` were
verified in private OPP layer `9a4fc6acbbca49bcb54323d007b783fa`.
The old H4 dense task medians were 2436.21/19272.27 us; the new first
pass was 2373.75/18759.77 us. After reinstalling the new wheel, object hash
matched in layer `bea1da7af4d0425988b58e001345133a`, and the repeat
was 2365.6/18729.4 us. The 2.6%-2.9% reduction is stable in these paired
samples, but the complete eight-case target of 1.8x versus C64 remains
unmet. The six unchanged routes serve as drift controls, not claimed S4
improvements.

Structured records with every measured repetition, launch count, BlockNum,
and raw CSV path:
[eight-case candidate](h4-quartet-s4-batch-msprof-card4-all8-summary.json),
[old H4 dense](h4-quartet-s4-batch-msprof-card4-old-h4dense-summary.json),
and [new H4 dense repeat](h4-quartet-s4-batch-msprof-card4-repeat-h4dense-summary.json).
