# Fork-only supply and solver-prefetch experiments

Frozen measured production source: `806455d42554868ea08d1126ee69584d29a904fd`.
Branch: `codex/flash-kda-general20-solver-prefetch-20261210`.
This is an experimental checkpoint, not a replacement for R1 and not a PR update.

The parent hybrid30 source is `5b53de62c1b98dc7c3e552af5d63a7ff9cadaf9d`.
It uses 30 Prepare / 10 Solve workers when the actual chunk/head job count reaches
4096, retaining R1 unified40 below that count. The new variable is a ready-only
one-job score/beta prefetch in dedicated solvers. Current MTE2 input joins precede
the next DMA issue. Alternate score UB banks are [0,8) and [16,24) KiB; beta banks
are 40/42 KiB. Original scratch starts at44 KiB. Default/unified Solve callers keep
their original join and numerical body. Current M/A publication, MTE3 retirement,
two-band consumer FREE, last readers and all Cube/FIX guards remain unchanged.
No mathematical/dtype change, extra launch, workspace or customer parameter.

## Actual correctness and provenance

Trace source09a455eb / wheel33aecd01086d passed smoke12, critical52 and crossover36.
Independent CPU readers checked actual O/state/workspace bytes, both layouts,
nonzero initial state, tails, poison/canaries, actor/slot/epoch journals and both
consumer final readers. Critical52:312heads/3840boundary windows/32states;
crossover36:216heads/864windows/24states. Actual solver records contain48847
issued=consumed prefetches. This proves use/drain, not instruction-level overlap.
The bounded 76case/152trace model is protocol evidence only.

Off806455d differs only by diagnostic constexprfalse and documentation. Fresh
smoke/critical and all20 S00/S11 passed literal O/state equality to the accepted
current PR outputs. Original FP64/case508 mixed goldens were reused with identical
inputs/thresholds; no fresh full golden generation is claimed. The existing BF16
recurrence / FP32 state-interface precision boundary is unchanged.

2286 Git blobs,22production source files,6compiled kernel copies,513RECORD rows
(512hashed),5actual mapped libraries and the successfully opened packed kernel
bind to the fresh wheel. Cached dependencies are exact pinned opbase/Catlass
sources plus task-private protobuf/Abseil; operator objects were freshly built.
Wheel e20610dd5427 SHA256:
`7216a1c27c891e9edf1b3de6710c38b7b376a15c81bdc6d41fef4a02f45bb8f2`.
Packed ELF SHA256:
`84cfef9e58becf3bb47d6bc55175b60a0b06531f834a9d542bc6401b8753abb3`.

## Complete operator performance

A2 chenlinxin@179.166.1.3, actual Ascend910B3V1 20AIC/40AIV, CANN9.2.
Fresh final eight cohorts and PMU all used physical1. Public full calls, same
inputs, warm2/repeat5, PR/R1/candidate/C64 then reverse. C64 P/H/F tasks are summed
per call before medians. All samples, including slow modes, remain retained.
Independent raw audit:3360tasks/2240calls/560ordered C64 triples/1600formal samples.
All320 actual O/state comparison groups passed. Scalar API wall remains separate.

|Scope|Result|
|---|---|
|Original8 vs PR|maximum NPU regression0.3734%; C06/C08 improve about2–3%|
|Multi-sequence C13–C20 vs PR|roughly5–36% NPU reduction depending case/state; much includes R1's prior gain|
|Candidate vs R1|maximum reduction3.6831% C15/S00; maximum regression1.4142% C14/S11|
|C10/S00 vs PR|34.721us vs33.011us,5.1817% regression; exceeds5% gate, candidate not default-promoted|
|Original8 attention-only C64 ratio|min1.834x; S11 C02 is1.7605x, no uniform stateful1.8x claim|
|Python wall|max regression16.46% C09/S11, reported separately|

C15/C17/C20 beat R1 in both forward/reverse medians; C19/S00 has one slightly
negative round, so it is not a stable universal gain. A separate parent30/prefetch
six-cohort control shows several equal cases and parent fast/slow modes. Do not
attribute the complete candidate-versus-R1 gain to prefetch alone.

## Current PMU, not an old-version ratio

Separate PipeUtilization diagnostics,6888 C32 and2324 C64 packed records,
198869numeric fields independently decoded using real freq.db and SDK formats.
At C20/S11, full40AIV capacity Vec is R1 49.774%, candidate51.147%, C64 47.077%.
Candidate Scalar absolute busy falls150461 to146726 core-us, while its capacity
ratio slightly rises34.474% to34.613%. Ratios are not the optimization objective.
Candidate AIC context aggregate MAC14.619%/Scalar71.645% is not a per-role physical
core measurement, proof of unique Scalar bound, or theoretical FLOPS utilization.
C64 Prepare alone is about67.86% Vec; full P/H/F uses the complete denominator.
Finalize has zero Mix blocks/AIV cycles. Pipes overlap and must not be added.
No90% Vec or hardware-limit claim. Main speed uses only trace-off samples.

## Preserved negatives and recovery

- uniform30/10 improves long cases4–5% but loses C14 by6.3–6.6%.
- uniform24/16 loses long cases11–19%; hybrid32/8 loses19–21%.
- Diagnostic-v2 C220 bypass-store only wrote first32B per128B. The corrected
  diagnostic uses two128B ranges; failed object/logs remain archived.
- Source cache extraction/link failures and prelaunch interference guards are
  retained and excluded from accepted timings. No service/card reset or shared
  install. All finite NPU runs exited.
- Validated R1 rollback: fork branch
  `codex/flash-kda-general20-persistent-r1-final-20261210`, commit
  `2d17f4c6a84a36736fc5b41d5387401a49e3643e`.
- Rejected pool trials: fork branch
  `codex/flash-kda-general20-supply-overlap-20261210` atbd4bfa466.
- Transposed state / diagonal Gamma column-block MMAD is only an unimplemented
  future proposal, requiring complete layout/lifetime/precision proof. Other
  chunk sizes remain allowed; none were silently substituted in this experiment.

Full20 table, raw op_summary, current PMU, source/build/wheel/open proofs and
reproduction tools are external at:
`C:/Users/w00929470/Documents/ChatGPT/flan/outputs/chunk-kda-c32-design/performance-supply-split-20261210`.
Read `flash_kda_full_operator_prefetch_20261210.md` and
`supply-hybrid-prefetch-full-v1-comparison.csv`.
Raw archive6158members SHA256:
`38ab934bc2d7749659999322107f22ea0dad1ee9fb2a04800c61cc35f2b32bdc`.
Actual tensor containers stay at the recorded private remote paths, not copied
into this production repository. A3 and physical24/48 remain untested this round.
