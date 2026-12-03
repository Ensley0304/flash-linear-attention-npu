# Partial D/Delta handoff evaluation

Baseline `3ff5d081`, H4 dense quartet, 2 producer + 2 consumer MIX groups per head. Each consumer has two AIV lanes and one AIC; both state halves must be complete before the next chunk's S3 uses the full KxV state. Existing safe H4/T128K trace (diagnostic, not a production lower bound) records consumer AIC S3 about 31 ticks, S8a about 12, AIV S4 about 23, S7 about 15, and state wait about 48 per chunk. The target 1.8× requires roughly 128 ticks/chunk versus the current about 212, so a partial handoff alone cannot close the gap.

Delta S6 currently performs one 128x64 MMAD and one 128x64 FP32 Fixpipe per consumer group (32 KiB GM). Splitting Fixpipe into two 64x64 calls keeps the same 32 KiB GM but adds one Fixpipe and at least one flag per chunk; both AIV lanes still must write their 64x64 state before next S3. Releasing the first half earlier cannot advance the last state half. Releasing the second half before S8b is equivalent, on the last-lane path, to the previously tested full-Delta early-ready experiment, which had no reliable gain on the epoch P/C baseline. Its maximum new overlap is bounded by one S7 interval (~15 diagnostic ticks) and the second-half Fixpipe duration, before the extra control cost. Do not implement this variant first.

D S3 currently performs one 32x64 MMAD and one 32x64 FP32 Fixpipe per consumer group (8 KiB GM). S4's AIV lanes independently consume disjoint 16x64 D token halves and produce disjoint Ccorr halves; S5 waits for both halves. Split D into two 16x64 Fixpipe calls, release lane0 after the first, lane1 after the second. Both lanes consume an early flag and the existing full-D flag every chunk so the hardware counters remain balanced; lane0 may do S4 between these waits, lane1 starts S4 after full D. The extra flag uses IDs 6/7 rotated every 15 ordinals, with no alias to existing IDs 0–5. The first flag is published on PIPE_FIX after the first Fixpipe, so its MTE2 consumer cannot read early. The existing full-D publication stays after second Fixpipe and the original helper's completion barrier. No additional GM, L0C, L1, UB, or launch. Two 16-row Fixpipes may cost more than one 32-row Fixpipe, so the net benefit is uncertain; full eight-case A/B is required and any precision/performance failure reverts this experiment.

## First complete precision gate

Private A2 Ascend910B3 card2/CANN9.2.0 wheel SHA256 `ad52aa763abcf35ef2deb47edae30cc4043df0dc47877f91a6ad9f1f6ef824d7`, built with `-j256` from source and staged kernel headers copied identically. The internal A2 DEV shim is confined to this wheel's private venv. H4/T16K smoke and all eight fixed dense/three-segment-varlen cases matched the FP64-validated checkpoint bitwise; every mismatch, max-abs, RMSE, and nonfinite count is zero. This confirms the split 16x64 Fixpipe address/stride mapping on the tested path, including the first and last chunk. It does not establish a performance improvement. Raw log: private server `pc-dsplit-full8.log`.

## Full-call A2 result and rollback

The exact committed `3ff5d081` arch22 source was separately rebuilt on the same private A2/CANN9.2.0 as wheel SHA256 `9f99e3ce9e284cc2ff510aaa786194ffb2274f62ce76ee6486f825c043f5641c`; its eight cases also matched the FP64-validated checkpoint bitwise. `msprof --task-time=l0 --ai-core=off` used the same card2, same seed and inputs, 2 warmups and 5 samples per route. C32 has one fused task per call (H4 dense BlockNum16); C64 has three tasks per complete call. The profiler checked card2 before and after each route; no external task was accepted. Durations below are medians in microseconds, with C64's three Task Durations summed per call.

| Case | D split | exact 3ff5 | C64 full | split/3ff5 | C64/split |
|---|---:|---:|---:|---:|---:|
| H4 T16K dense | 2323.92 | 2247.72 | 2252.76 | 1.0339 | 0.969 |
| H4 T128K dense | 18416.72 | 17745.92 | 19152.74 | 1.0378 | 1.040 |
| H8 T16K dense | 2808.46 | 2805.32 | 2902.80 | 1.0011 | 1.034 |
| H8 T128K dense | 22323.32 | 22289.60 | 23433.34 | 1.0015 | 1.050 |
| H4 T16K varlen | 1737.62 | 1736.24 | 1908.12 | 1.0008 | 1.098 |
| H4 T128K varlen | 13755.08 | 13768.38 | 16309.50 | 0.9990 | 1.186 |
| H8 T16K varlen | 2434.64 | 2432.40 | 2697.00 | 1.0009 | 1.108 |
| H8 T128K varlen | 19270.64 | 19293.24 | 21981.68 | 0.9988 | 1.141 |

The only changed route, H4 dense, regressed 3.39%/3.78%; unchanged routes drift at most 0.15%. Two partial Fixpipes plus an extra CrossCore set/wait per lane cost more than the first half's useful S4 overlap. It remains far from 1.8×. **Reject and restore `3ff5d081` kernel source.** Do not infer that more fine-grained Delta flags will help: both state halves are needed for the next S3, and splitting Delta adds the same Fixpipe/control overhead while its only new lead is bounded by S7's ~15 diagnostic ticks. The source diff is preserved outside the repo as `outputs/chunk-kda-c32-design/pc-dsplit-experiment.patch`. Candidate/baseline summaries are `pc-dsplit-card2-summary.json` and `pc-3ff5-card2-summary.json`; raw CSV and occupancy records are `msprof-pc-dsplit-card2-raw-csv.tgz` (SHA256 `f529a3e5dc6b5b23a939a5d84f5b0a03785ec5ab48711c5c9c284efe1c749f0a`) and `msprof-pc-3ff5-card2-raw-csv.tgz` (SHA256 `f719fd97c560409c3d4859b00a3a1daf93a5bab7f1df14494677761ed657f423`). Raw eight-case precision logs are `pc-dsplit-full8.log` and `pc-3ff5-full8.log` in the same output directory.
