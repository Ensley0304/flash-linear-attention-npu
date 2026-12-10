# Scalar scheduling checkpoint, 2026-12-10

This fork branch records an unpromoted experiment. PR #1526 is unchanged. The best validated implementation remains R1 source94c4aab5 / delivery2d17f4c6, saved on codex/flash-kda-general20-persistent-r1-final-20261210.

Actual sources and private CANN9.2/A2 20AIC/40AIV wheels:

- CU-span cache acaf140c / f4482b476a70.
- E-only issue overlap ae37539b / 73a4fcb3b7a9.
- Full Gamma preload 4cb79258 / ff246226fe80, wheel SHA256 d5aa8141a957c826a7cb7086dd5208b20f51fcf0859b3f042d5c8e8a022125e6; packed object SHA256 caab4ca11c4ca0343c0fe54ab2dd83d5894a45fc2bd80d650f028663d33b5b12.

Each candidate passes smoke12, selected52 critical calls (independent CPU read:52 whole/312head/3840boundary windows/32states), and all20 shapes S00/S11 literal O/state identities. Actual input/output bytes preserve the already accepted original FP64/case508 mixed errors. This is not a new computation of unchanged goldens. Source archives, six compiled kernel copies, wheel RECORD and five mapped libraries are byte-linked; actual key16/17 ISA proves Gamma/E issue order. Mathematical operations, dtype, per-result accumulation order, state endpoints and all real lease/FIX protections remain unchanged.

Full-call off comparison uses seven cases C08/C13/C14/C17/C18/C19/C20 and S00/S11. CU cache and E-only have four-cohort ABBA controls. Gamma has six cohorts R1/E/Gamma/Gamma/E/R1, with warm2/repeat5 and all ten formal samples/provider retained. Gamma versus R1:

| Case | S00 gain | S11 gain |
|---|---:|---:|
| C08 | -0.506% | -0.018% |
| C13 | -3.039% | -2.926% |
| C14 | -0.116% | +0.135% |
| C17 | -0.246% | -0.089% |
| C18 | -0.068% | +0.060% |
| C19 | +0.131% | +0.090% |
| C20 | -1.980% | +0.215% |

Negative gain is slower. No candidate demonstrates a stable net benefit. R1 is retained; this source is not promoted or pushed to the PR. E-only's earlier isolated C20S00 gain does not reproduce in the later three-provider control. No new full20/C64 performance or Gamma PMU claim is made. AIC/AIV Scalar ratios and Vector occupancy are diagnostic evidence, not delivery targets.

Two external occupancy interruptions and earlier harness failures are retained outside the repo. Interrupted or failed preflight runs are excluded, with no foreign process termination or service/card reset. Accepted reverse cohorts completed after a fresh idle guard. Exact source/package/actual-container paths, all raw CSVs, independent local reviews and failure receipts are in the external performance-scalar-20261210 folder under outputs/chunk-kda-c32-design, indexed by scalar-stage-report.md. Original R1 full20/C64 evidence remains in performance-roofline-20261209. A3 and24/48 candidate runs are not claimed. No approximation, threshold relaxation or new chunk size is included.
