# G1: fixed-resource complete Prepare batching

A=`bb1528d4`, B=`0bc7f55b`, exact control=`acd0c70b` frozen objects. Both
compile-time switches remain false by default. This checkpoint implements and
tests both complete stage changes, their combination, and separate V128 lag
stacking. Public dispatch, CP/C64, P/C counts, state/gate precision and epoch
protocol are unchanged. No double-head or new P pool. G2–G6 remain unimplemented.

The fixed8 full task improves about11–12% for both H8 dense cases. Isolated
S0 improves about16%; replayed H/HO objects are byte-identical across old/A/B/AB,
so this is an online Prepare improvement, not a claim of faster recurrence.
The fastest previously accepted P12 route is still faster than AB fixed8 for
H8 dense. Neither result completes the eight-case1.8x goal.

## Implementation and actual commands

`norm.h::NormalizeQkRows32` combines Q/K's independent16 rows into32 rows,
using the original per-row128→64 pairwise Add/WholeReduceSum/epsilon/Sqrt/Div
order. `prepare.h` loads Q/K into disjoint4KiB raw ranges before normalization,
retains FP32 qNorm/kNorm and original BF16 factor boundaries. UB180KiB is
unchanged; the design records every changed scratch's last consumer, including
the dead dtBias range reused by the larger Brcb blocks.

`factors.h::RowVectorSub16` uses two64-mask,16-repeat commands per broadcast
difference, preserving forward/reverse operands and every Exp/Mul/Cast order.
No extra GM transfer or normalization, no early flag, FMA or new precision.

The completed S0-only simulator has two jobs per AIV, both lanes present.
Dynamic per-AIV counts are Sub192→24, VCADD/Sqrt/Brcb8→4, VCONV32→28,
VMUL48→36, VDIV12→8; Exp24 is unchanged. Sub's total384 repeats are unchanged.
Disassembly confirms actual generated commands. Static Sub sites increase3→6
because a16-row loop becomes six straight commands; they must not be reported
as fewer static sites. Total static AIV command sites964/912/927/876 for
old/A/B/AB are a separate observation, not dynamic work or a busy-time bound.
This component contains no S1/S2, recurrence or ring credits and is not a full
fused steady-state instruction trace.

## Device and correctness

Actual A3 Ascend910_9362, root@199.211.3.2, CANN9.3.0.P009; identity and NPU
mapping checked. Forward models use physical7 (card3/Chip1), reverse physical15
(card7/Chip1). Every row compares all variants/C64 on its own chip and session;
no cross-chip time ratio. Attention-only formal scope, warm2/repeat5, exact
Task Duration names, C32 one MIX task/launch, C64 three tasks per invocation.
Wall times remain separate in case receipts. Each kernel starts from the same
initial state; correctness exports state separately, timing exports none.

- 20 input patterns ×4 versions=80 component launches:zero,basis across tile
 boundaries,unique,random,extreme; H4/H8 and1/3 steps. Normalized FP32 Q/K,
 six BF16 factors, metadata are bytewise equal; CPU norm maxabs≤5.961e-8.
- 40 complete short cases cover four versions ×1/2/3/5/9 chunks ×zero/nonzero
 initial state, poison, four-slot wraps and six replay/full modes. All output,
 final-state and prepared fields bytewise. Quartet's initial-state support is
 not extended.
- All8 model inputs preserve seed20261201, B1/K=V128, real V/g/beta/scale and
 cu=[0,T/8,3T/8,T]. Candidate output/state and full-T unique prepared stream
 (Qplus/Kplus/Kres/M/A/beta/gamma,28KiB+640B per29KiB record) equal the exact frozen
 route. No short ring replay. Capture is outside timing; timed FULL still
 prepares and computes everything in its single launch.
- Direct CPU FP64 diagnostics and original `mixed_tolerance_bm` output pass all8:
 two changed H8 dense cases rerun FP64 directly, six bytewise-equal cases reuse
 the exact frozen object's prior FP64/mixed receipts, rechecked by SHA.
 Output NRMSE .0041355–.0043383, maxabs3.17e-5–5.405e-5, output/state
 nonfinite0. No ATK runner is used.
- Case508's actual comparator is high_precision, small_value1, BF16 error
 threshold.00396728515625/balance.0078125; FP32 both6.103515625e-5.
 The auxiliary FP32 exported state fails that strict FP32 gate in the original
 too (e.g.H8 longdense maxabs.00053937). Finite/bytewise state is not a passed
 formal FP32-state gate. Do not relax the rule or describe all outputs as passing.

## Stage and full-call measurements

Isolated64-job S0 service,32 jobs/lane, same chip7, medians old237.755,
A218.496, B217.456, AB199.576, old-again236.416us. It includes the real factor
and metadata GM stores, excludes diagnostic dumps, Cube/solve/credit/recurrence.
It is not the producer's service rate under the full workload.

H8 native full control/A/B/AB with frozen DGL old/new/old, microseconds:

|T|Old/A|A|Old/B|B|Old/AB|AB|AB/old|
|---:|---:|---:|---:|---:|---:|---:|---:|
|16K|2948.421|2745.665|2949.721|2827.503|2953.201|2606.088|.88246|
|128K|23819.844|22027.480|23815.444|22765.985|23812.284|21013.040|.88245|

Reverse AB/old/AB: long20974.120/23789.804/20968.861, short2608.308/
2939.301/2605.848us. A/B long also confirm21992.341/23794.704/21991.521
and22762.345/23803.724/22766.205. The new-compiled false/false control differs
from the frozen old object's hash after helper inlining; full-call deltas
about0.0–0.4% are disclosed separately in raw results. They cannot account for
AB's11–12% gain, but forbid claiming default binary identity.

Eight-model forward and reverse ratios (AB/old, all valid):

|Case|Forward ratio|Reverse ratio|Reverse old us|Reverse AB us|C64 full us|C64/AB|
|---|---:|---:|---:|---:|---:|---:|
|H4 16K dense|.97615|1.00308|2025.600|2031.839|2434.711|1.1983|
|H4 16K var|.90860|.92484|1803.364|1667.827|2030.939|1.2177|
|H4 128K dense|.93680|.97026|16503.771|16012.980|19739.385|1.2327|
|H4 128K var|.96890|.99093|14832.284|14697.766|16808.364|1.1436|
|H8 16K dense|.88807|.88884|2966.201|2636.488|3062.158|1.1615|
|H8 16K var|.90609|.92780|2595.928|2408.512|2854.963|1.1854|
|H8 128K dense|.88405|.88269|23800.684|21008.640|24095.738|1.1469|
|H8 128K var|.98479|.99917|20902.783|20885.482|22532.270|1.0788|

No ratio combines sessions. All5 samples/min/median/max and wall values are
in raw JSON/CSV. H4 longvar is positive in both orders but noisy: reverse AB
range14484.471–14837.883, second AB14494.891–14844.724; its.9% median gain
is lower confidence than the other retained candidates. It remains opt-in
with the exact old route available for coordinator review.

Fixed-resource proposed selector retains AB for six cases, original for H4
shortdense (reverse regresses) and H8 longvar (not distinguishable from noise).
Best private selection retains frozen P12 for both H8 dense instead: same-session
P12 medians2494.710/20278.575, C64/P12 1.2275/1.1882,20MIX not16MIX. Other
six follow the fixed selector. These are two different tables/claims; P12 is
not part of the G1 gain. No public router is changed.

Mapping remains: H4dense16MIX8P8C/V64, H8dense16MIX8P8C/V128,
H4var16MIX8pairs/V128, H8var20MIX10pairs/V128. Longest chains at128K are
4096/4096/2560/3584 chunks;16K scales1/8. H8 has not gained more consumers.

Separate AB/AB+lag/AB test: long21022.100/21057.399/21027.000,
short2616.248/2630.008/2619.448us. Lag ratios1.00168/1.00526,
so do not stack it into the chosen H8 FULL baseline. Its complete implementation
and previous HO gain remain; this is not a partial or failed implementation.

## Whole-kernel causal evidence and remaining A5 gaps

Sparse independent GM records cover all8 P/AIC and consumer heads, both AIV
whole-chunk owners at chunks8/9/128/129. New MTE2_S acquires distinguish a flag
issue from actual input start; S2 VectorDone, M/A MTE3_S and S1 FIX_S boundaries
observe true completions. Schema/decoder and raw bins are archived. Output and
state are bytewise equal to trace-off production; v3 also checks every field
in the last four prepared records against trusted full-T data. No tensor,
event-counter or metadata region is used as trace storage.

Local sampled baseline/AB phase medians: gate119/119, norm0 62/42,
norm1 61/43, score0/1 45/35, projection0/1 39/33–34, S2 Vector116/116;
S1 inputDMA17/17, S1 M/FIX32/32. These are fence-perturbed local elapsed,
baseline chip11 versus AB chip7, not a precise same-chip phase speed ratio.
Same-chip component and FULL A/B/A above establish actual performance.
Consumer D→Ccorr26/26 and solve-acquire≈5–5.5 show no shortening of that GM
bridge; don't sum lane waits or use cross-core timestamp differences.

Trace v1 AB was bracketed by old DGL production and therefore cannot measure
AB instrumentation overhead. v2/v3 fix the bracket to actual AB trace-off
objects; use v3 for suffix-validated phase observations. Formal timings use
no trace. In v3 the production/trace/production medians are21094.439/
21686.386/21103.139us, about2.8% instrumentation overhead. Full-fused
instruction simulator is not claimed; completed S0
component timeline and output-preserving integrated sparse data have distinct
scopes. This is still fixed separate P/C, not A5's same-MIX P/H/O topology.

Unchanged boundaries, to be addressed only in later roadmap stages: all six
factors/metadata publish together; Q/K/Kres GM→L1 all precede D-ready; M/A DMA
starts after Ccorr+solve join; score halves remain interleaved with projection;
whole Delta/state GM completion gates next D. Y FIX→L1 protection remains.
No unsupported A3 UB→L1 or L0C→UB direct path is assumed. G1 does not establish
hardware saturation or invalidate the later stages.

## Reproduction, artifacts and exclusions

Local evidence root:
`C:/Users/w00929470/Documents/ChatGPT/flan/outputs/chunk-kda-c32-design/prepare-vector-batch-20261204/`.
Remote private root:`/data/codex-kda-c32-prepare-batch-20261204`.
`g1-evidence-v3.tar.gz` contains loaded SHA-addressed objects, original precision
receipts, raw profiling CSVs/occupancy/PID ancestry, short/component results,
trace bins/decoders, simulator bin/JSON, and42 exact rebuild comparisons.
Source archives/manifests and hash receipt identify the measured snapshots;
final source archive is checked against this checkout by the report tool.
There is no wheel/OPP installation for this private explicit14-argument sync
base entry. C64's actual strace-confirmed manifest120 files is unchanged.

Build:`PREPARE_BATCH_BUILD_DIR=build-v1 bash tests/compile/build_c32_prepare_batch.sh`
and `PREPARE_SELECTED_BUILD_DIR=selected-ab-v1 bash tests/compile/build_c32_prepare_selected.sh`.
32+10 TUs use all available build cores, O2/dav-c220/P009. Trace-only macros
are separate objects; `ab-production-v1` is the correctly matched trace-off
bracket. All source/flags and executed commands are in archives and launch.json.
Run recipes:`run_c32_prepare_batch_a3.sh`, `run_c32_prepare_eight_a3.sh`; precise
later reverse invocations live in `confirmation-v2/launch.json`. All launchers
recheck actual physical IDs/health and preserve foreign/unknown PID observations.

Offline audit:`python tests/report_chunk_kda_c32_prepare_batch.py <unpacked>
--source-archive <source-v4.tar> --source-root <repo> --output <verified.json>`;
`analyze_chunk_kda_c32_prepare_sim.py <unpacked> --output <counts.json>` validates
both lanes' dynamic counts. CSV task sums are recalculated, not trusted from
summary alone. Reported1e-9us serialization allowance handles Python3.12 sum,
not precision or performance acceptance.

Preserved invalids: reverse-v1 pre-kernel TSD507033/hdc (no task), confirmation-v1
occupied before launch, early eight-v2 init failure, eight-v3 missing imported
mixed helper after four valid H4 rows (fixed; H8 rerun), three eight-v3 long
native reverse rows with foreign PIDs. Good H4 rows were retained explicitly,
not stitched within a ratio. A non-target shortH4 varlen original HO state gate
failed before candidate entry; not generalized into an AB failure or added as
an eight-model requirement. None of these rows counts toward acceptance.

Next work is coordinator review of G1 and the fixed-core roadmap's G2, with
its own exact buffer/ready/lease design. No G2 code was started in this turn.
