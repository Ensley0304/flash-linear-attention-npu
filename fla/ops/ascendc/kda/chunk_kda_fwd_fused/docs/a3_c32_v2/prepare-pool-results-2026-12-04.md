# Bounded H8 shared Prepare pool: device results

2026-12-04. Private opt-in only, baseline85147d98; source branch
`codex/kda-c32-prepare-pool-a3`. This is a completed P12 scheduling experiment,
not final1.8x completion. Original/A/B/D/G/Delta objects remain exact fallbacks.
Design, ranges and ownership: `prepare-pool-design-2026-12-04.md`.

## Result and interpretation

Two new H8 dense routes use12P+8C,20 resident MIX groups, each consumer one
head. No head-pair consumer, state migration, new numerical formula or ring
expansion. Four existing records/head and real FREE leases remain. The
all-T factor tensor held by the test harness is an untimed correctness/replay
reference; the new FULL kernel never reads it and does not use it to avoid
bounded-slot backpressure. Production payload5.65625MiB+28.5KiB epochs fits
original workspace reservation5989504bytes. Producer whole-job owner alternates
by local ordinal, not global chunk parity. S0(next) and S2(current), and S1(next)
and S2(current), remain independently schedulable. No full-pool instruction
simulator track was collected; source/finite protocol and full device tests
establish correctness, while net speed is established by untraced Task Duration.

Same A3 Ascend910_9362/CANN9.3.0.P009, physical11=NPU5 Chip1. Old16-group
DGL vs P8 control in20 vs P12 in20, warm2/repeat5. P8/P12 consumers occupy
same physical groups12..19. This control exposes a~3% protocol/mapping cost;
it must not be hidden when attributing P12 gains. Forward batch medians(us):
H8T16 legacy2965.381 / P8 3065.179 / P12 2454.191;
H8T128 legacy23820.764 / P8 24690.206 / P12 19738.486.
Reverse P12/P8/legacy/P8/P12 confirms:
H8T16 2469.570 /3057.959 /2962.820 /3060.919 /2444.071;
H8T12819616.488 /24609.929 /23830.223 /24681.007 /19596.749.
Against matched legacy DGL, both target dense cases improve~17–18%.
The experiment changes supply binding/core distribution, not H-only arithmetic;
no new H-only speedup is claimed. Prior bridge/core6.7–10.7% is not FULL gain.

## Final selected eight, one context/session on physical11

C32 one MIX task/launch; C64 Prepare+H+Finalize3 tasks per call, summed by
invocation. Both attention-only, final-state export disabled in timing;
correctness separately exports it. Untraced O2, warm2/repeat5, all raw samples
and min/median/max in `selected-eight-v3/summary.json`. Task tail verified
as7 C32 calls then7 ordered C64 triples; no adapter kernel omitted. Wall
samples stay in harness JSON, never substituted for Task Duration.

|Case|Private route|C32 us|C64 full us|C64/C32|Output NRMSE|Output maxabs|State NRMSE(aux)|
|---|---|---:|---:|---:|---:|---:|---:|
|h4-t16384-dense|gl|2021.979|2390.573|1.1823|0.004194|3.169676e-05|0.003651|
|h4-t16384-varlen|g|1787.305|2036.140|1.1392|0.004135|3.190166e-05|0.003403|
|h4-t131072-dense|dgl|16504.251|19856.143|1.2031|0.004338|4.192096e-05|0.003858|
|h4-t131072-varlen|old|14927.802|16774.805|1.1237|0.004228|3.583761e-05|0.003552|
|h8-t16384-dense|pool12|2461.231|3036.720|1.2338|0.004311|4.271113e-05|0.003828|
|h8-t16384-varlen|l|2619.828|2798.524|1.0682|0.004305|4.271113e-05|0.003819|
|h8-t131072-dense|pool12|19979.321|23963.781|1.1994|0.004204|4.120342e-05|0.003659|
|h8-t131072-varlen|old|20876.943|22338.253|1.0700|0.004140|5.404785e-05|0.003421|

Every row passes original mixed_tolerance_bm output gate; output/state
nonfinite=0. Original CPU FP64 oracle is unchanged, then comparator uses its
original FP32 golden policy. Six exact fallback receipts from85147d98 reused
only after source/input-factory/loaded .o hash match; all eight current runs
again check outputs and states bytewise against matching dtype topology.
H8 new pools have new direct FP64 receipts in `pool-accuracy-v2` and are
output/state bytewise to DGL. Auxiliary FP32 exported final state fails the
strict FP32 mixed threshold already in original V2: it remains explicitly an
auxiliary failure, not promoted as a passed model output. Fixed model cases
request no final state; no tolerance was changed. No ATK task/runner executed.

## Correctness and artifact evidence

P8/P12×2/3/5/9 chunks, zero/nonzero initial state: output/state bytewise, ring
wrap/tail pass. Finite actor model also covers512/4096 chunks, bounded leases,
local owner alternation and unique writer. It does not model CANN visibility.
Current harness additionally compares last min(4,N) chunks' Qplus/Kplus/Kres,
M/A and beta/gamma against original full-T prepared bytes, and score factors/
FP32 score against P8; short2 and both full H8 targets pass. These are host
checks after completion, outside timing, with no additional candidate kernel.
Additional adversarial initialization passes10 cases: 2/3/5/9 chunks with
zero/nonzero initial state, plus both fixed H8 targets. Before each P8/P12
correctness launch, output/final state are NaN and workspace is0xa5. Every
head's output/state and prepared suffix still match, excluding stale-buffer
false passes. `--pool-poison-check` is optional, disabled in formal timings;
its Torch fill tasks are outside the candidate, and have no performance claim.
Production .o files are unchanged by this test-only addition. Measured driver
source and final source-with-extra-checks are separately archived.

Pool12 .o SHA2569b15a33e9c6e89a1e233e558c798d4c2d19c2eab17435595da902edfd417857a;
P8fd92c59b9385f29b1698f55e4e79fb1d3743f9d8f4a811d8b7d12923a5bbddd3.
Both freshly rebuilt final .o files byte-identical to measured objects.
Explicit14-argument hardware-sync-base ABI on all private objects. Runtime
entry rejects non-H8/dense/non20-block inputs; test launch checks exact
20-AIC SoC Ascend910_9362. No public capability range expanded.
C64 previously strace-confirmed manifest revalidated120 files unchanged,
SHA256ead42fd75ca3cf4b0f0232107f833e74ff8dc08e8c43910272e1d7edc1ab7f9d.

PID ancestry guard before/during/after all formal rows found no foreign or
unknown device PID. Several separate-process trials stalled before first
kernel in torch.npu.set_device (TSD waiting subprocess response); logs retained.
No candidate AI Core task had started. Single-context eight-case collection
completed normally. Only this task's stalled process was terminated; no driver,
service, other process or environment was changed.

Supply v2 baseline trace and local elapsed bounds are in design. It is
bytewise to production and supports the supply hypothesis, not a full P12
pipeline track or busy measurement. H-only has no online producer rows; stale
v1 replay tail excluded, v2 cleared. Consumer delta-arrival/state and D/Ccorr
boundaries retain explicit completion observations. Do not add elapsed spans
or subtract unsynchronized cross-core clocks.

## Retained checkpoint and next question

Select P12 only H8 dense16K/128K; remaining six retain exact85147d98 choice.
All8 C64/full ratios1.0682–1.2338, below1.8. Private selector JSON records
exact route/hash; public/default/C64/CP untouched. Next highest-value evidence
is P12's remaining factor vs consumer completion wait, then decide score-first
or consumer work. Baseline S1-complete33ticks versus projection-half39 cannot
alone establish score-first ROI because S1 input DMA is mixed with wait; do
not launch a second variable solely from an earlier ready flag. No doublehead,
W/U, new state format, half-FIX, ring-depth or barrier sweep in this checkpoint.

## Reproduce and inspect

Local artifact root:
`C:/Users/w00929470/Documents/ChatGPT/flan/outputs/chunk-kda-c32-design/prepare-pool-20261204`.
Remote root `/data/codex-kda-c32-supply-20261204`.
Evidence `pool-evidence-v3.tar.gz` SHA256
`0b8a0160e0b7270d2b398d1fa0f172a2bc60ffebae2e33598ffdb9b91311dc2b`;
final source `pool-source-v3.tar` SHA256
`21ce8ccb62495238327ac3d62b90cedc264b52689f195238974d1f6a9050aed6`.
Measured-driver archive `pool-source-final.tar` remains separately preserved;
production kernel/build files match final source after LF normalization (only
the trace header's final CR removed). Fresh LF-source compilation is again
byte-identical to measured .o. Other later additions are test-only optional
poisoning/offline verification, with no production instruction change.

Build: source target CANN; `POOL_BUILD_DIR=pool-rebuild-final bash
tests/compile/build_c32_pool.sh`. Both translation units compile concurrently.
Run commands are archived as `run-trace.sh`, `run-pool-short.sh`,
`run-profile-pool.sh`, `run-confirm-pool.sh`, `run-selected-batch.sh`.
Poison validation entry `tests/check_chunk_kda_c32_pool_poison.py` reuses the
same raw ACL objects. Offline verifier:
`python tests/report_chunk_kda_c32_pool.py <extracted-evidence> --source-root
<repo> --output <report.json>` validates30 source files, measured hashes,
raw5-sample medians/ordered C64 sums, PID/mapping guards, ten poison cases.
Tracked receipts are `evidence/prepare-pool-{artifact-receipt,verified-results}.json`.
No server jobs remain running at this checkpoint.
