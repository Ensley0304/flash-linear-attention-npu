# Ready-only two-job Solve experiment: not adopted

Measured off source `a1af774864357e9c81c7c2c8f05afeacd23d1358`, trace source
`7503664610a69edab0d31826f534ef052e091d64`. Fork branch
`codex/flash-kda-general20-solve-pair-20261211`; no PR update.

Two ready independent jobs use disjoint score/beta and scratch UB, each retaining
its original FP32 update order. Each inverse step emits A/B VMLA before one
Vector barrier. Both original BF16 casts and all four M/A stores really retire
before either publication. Never block for second readiness; absent readiness
runs the original single-job body. No math/dtype/API/workspace/launch/slot/FREE or
Cube/FIX change. Native/unified paths and all original state endpoints remain.
Scratch44..108/108..172KiB fits the existing188KiB allocation. Real off ISA proves
two VMLA before common BAR (H4 has address instructions between; H8 adjacent).

Actual A2 Ascend910B3V1,20AIC/40AIV,CANN9.2,physical1. A3/24 not tested.
Trace smoke12/critical52/crossover36 pass exact O/state, two layouts/seeds/tails,
poison/canaries/readonly/owner-slot epochs. Independent CPU actual-byte review:
critical52whole312head3840windows32states10workspaces; boundary36whole216head
864windows24states6workspaces. Actual raw counters51640paired-second jobs,
issued=consumed and firstInputs+pairedSeconds=jobs. Model76case/152trace is protocol
only, not hardware/performance evidence. Original FP64/case508 golden/thresholds
are reused, not freshly recomputed; literal output/state equality means unchanged
errors against those accepted goldens, not FP32-main-state precision.

Fresh off source differs from trace only by diagnosticfalse and documentation.
Off smoke/critical plus public20shape S00/S11 exact40 (80calls) pass. Fresh source
2286Git blobs/22op files/6compiled kernel copies/wheel513RECORD rows512hashes and
5actual mapped libs bind. Local wheel rechecks allRECORD/7ELF; actual C17/C20 packed
successful open is independently decoded from raw per-PID strace. Those14 identity
calls are excluded from formal performance.

Off wheel4f6555b608a0 SHA256:
`4c9aecc997d788f7395395a6b84d5eee5a9e90508fdb12bf7eb11e184e7af4e0`.
Packed ELF SHA256:
`90533a4d59de92fe5155996faaec26a1415ffce625abb81fe07df6ab066be820`.

Full public forward control R1/ParentPrefetch/Pair/Pair/ParentPrefetch/R1,
warm2/repeat5 per cohort,traceoff/l0/ai-core-off,same raw input/chip/session.
Independent original CSV audit588calls/420formal samples/84actual output groups.
All raw samples retained; wall separate. Positive below means lower latency.

|Case|S00 vs parent%|S11 vs parent%|
|---|---:|---:|
|C08|-0.054|0.111|
|C13|0.057|-0.847|
|C14|-0.515|0.067|
|C17|-6.443|-6.604|
|C18|0.126|0.151|
|C19|0.668|-0.534|
|C20|-0.159|-0.047|

Reject promotion: C17 regresses6.443/6.604% pooled; both forward/reverse rounds
regress6..7%. C19/S00 pooled+.668% has opposite-sign rounds, not stable. C20/S11
-.047% is flat; its improvement versus R1 was already in the parent, not pairing.
The implementation is complete, but fewer inverse barriers do not improve the
full dependency chain. Delayed first publication, extra second-DMA join and code
size are possible costs; no unique causal attribution without further timing.
No redundant full20performance/C64/newPMU run after this failed ROI gate;
full20precision has passed. No new Vec ratio or90%/Vec-bound claim.

CPU wrapper first used named instead of positional paths; only CPU invocation
was corrected, no NPU rerun. ISA reviewer v1 incorrectly required literal opcode
adjacency; H4 Scalar address setup was accounted for in v2 without relaxing the
no-intermediate-Vector-barrier check. Original failures are preserved.

Rollback R1: `codex/flash-kda-general20-persistent-r1-final-20261210` at2d17f4c6;
parent: `codex/flash-kda-general20-solver-prefetch-20261210` at58086ef9c. Their
packages/objects/source are untouched. This fork records the rejected candidate,
not a default-route replacement. All finite NPU tasks exited; no shared install,
foreign task/service/card changes.

Full table/CSV/raw/ISA/identity/actual receipt index:
`C:/Users/w00929470/Documents/ChatGPT/flan/outputs/chunk-kda-c32-design/performance-solve-pair-20261211/flash_kda_solve_pair_20261211.md`.
Raw archive848members SHA256:
`ef608925f13f18741614a84b424e2b8d68e6527e9eb30619b1d40d74c43214e7`.
Large actual PT stays at the recorded private remote paths; source tar/bundles
and exact off wheel are downloaded locally. Final delivery only updates this
validation record; production kernel/Host bytes stay equal measured a1af77486.
