# Development turn handoff

This development chat reports **once**, immediately before its final reply, to the main coordination chat `01a22f4a-c1f5-7931-8172-9eadb5d2a937` (local host). Do not send a cross-chat message for every build, probe, or intermediate experiment. Continue authorized work within the turn without waiting for coordination replies.

The handoff states the retained source commit and any experimental candidate/fallback; the exact precision gate and same-device full-call performance numbers with sample/statistical scope; kernel and launch count; source/object/OPP or raw evidence paths; failed candidates and the reason they were not promoted; the current bottleneck; the next highest-return step; and whether work is still running. A planning or source-only audit is labeled as such and never reported as a device result. If the main chat cannot be reached, include the same complete handoff in the final reply. The eight fixed dense/varlen cases and 1.8× goal remain open until actually measured and passed.

2026-12-04 bulk-L0 phase A: device validation and same-A3 eight-case measurements
are closed; see `bulk-l0-results-2026-12-04.md`. H-only gains about 1–2%, but FULL
has no sufficiently clear net gain to promote a route. All original fused
fallbacks remain. No slot pipeline/double-head/state rewrite was attempted.
Future private replay launches must explicitly initialize hardware sync base
with the matching 14-argument ABI; preserve the old 13-argument objects/evidence.

2026-12-04 scheme-one B: independent L0 slot protocol and same-A3 core/full
measurements are closed in `l0-slot-pipeline-results-2026-12-04.md`. B remains
a private opt-in checkpoint: 3 core medians improve 0.55–0.70% over A-only; full
eight-case C64/B ratios 1.0135–1.1757x, some tiny deltas overlap noise. Sixteen
component pattern/layout cases, 12 short recurrence cases and eight full
output/final-state bytewise checks pass; direct FP64 nonfinite=0, formal threshold
undefined as before. Completed component instruction track proves physical
MTE1/M/FIX overlap; integrated sparse trace has unchanged output/state but added
fences and dump overhead, not a full-H busy timeline. Full-H simulator aborted
in its model and provides no usable complete track. Original/A-only/B14-argument
objects, hashes and raw CSVs are archived; no public route change or double-head.
No NPU work remains running at turn handoff; next structure waits for evidence
review rather than extrapolating core percentage into fusion.

B confirmation addendum: reverse-order B/original/B confirms H4 dense16K/128K
and H4 short-varlen small net improvements; H8 long-varlen initial gain is not
reproduced (B/original about1.0014–1.0015). New private per-case baseline selects
B for those three H4 cases and exact original for the other five. No public
route is changed. Trace observation version2 moves D M_S wait after E issue and
excludes the GM dump from standard state-observation span; representative short/
long traces are again output/state bytewise. Completion observations are upper
bounds with fences, ordinary B AIC fields are mixed issue intervals.

2026-12-04 BF16/Early closure: see bf16-bridge-results-2026-12-04.md. Original mixed output rule extracted and passed all8; auxiliary FP32 state fails already in original and is reported separately. Four private cases retained after reverse confirmation; others exactold fallback. Delta/core gain is not fusion gain. Next authorized work is safe supply diagnosis and boundedH8dense12P8C; no doublehead or public router change.
