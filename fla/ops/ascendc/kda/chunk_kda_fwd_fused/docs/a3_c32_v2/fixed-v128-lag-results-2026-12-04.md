# Fixed-resource V128 output lag: measured result

Implementation checkpoint `da845100` plus trace-observation correction in the
final evidence commit. Parent `9e982f0d` and its accepted private P12 selector
remain exact fallback. No public route, C64/CP, dtype, state formula, producer
count, or consumer mapping was changed by this experiment. No push/PR.

**V128 lag is implemented and correct. Its fixed P8+C8 FULL gain is not
confirmed, so it is retained as a private experimental option, not promoted.**
This does not negate its real issue/retirement mechanism or the separately
measured HO improvement. It also does not complete the entire A5 pipeline.

## Correctness and artifacts

Native entry `tests/compile/chunk_kda_c32_fixed8_lag.cpp` is14-argument,
explicit hardware-sync base, H8 dense/taskCount8/blockNum16 guard. The original
producer and consumer loops are reused. The former dormant previous-output
branch now handles ValueDim128, including all head strides/A/Y/E banks.
`pc.h` retains exact quartet64 behavior and keeps default LagOutput=false.
See [alignment and lifecycle](fixed-v128-lag-a5-alignment-2026-12-04.md) for
actual source lines, banks, ready/free, four-chunk fill/steady/drain.

A3 and A2 each passed10 short runs:1/2/3/5/9 chunks, zero and random nonzero
initial state, NaN output/final and0xa5 ring poison, all128 columns, both E/A/Y
banks, four-slot wrap and complete tail. FULL/HO output+finalstate and H
finalstate are bytewise DGL; prepared suffixes match full-T trusted fields.
H4 quartet's existing nonzero-initial-state restriction is not extended.

All8 fixed model outputs pass the **original** Python mixed_tolerance_bm rule.
No ATK runner/input/threshold changes. NRMSE0.00413550–0.00433830,
maximum absolute error<=5.404785e-5, output/state nonfinite0. H8 dense was
directly recomputed against CPU FP64 this turn and bytewise-lag equality links
it to the same result. Six unchanged routes reuse exact-object prior FP64
receipts and have current-run output/state checks. Exported FP32 finalstate
strict mixed still fails, including original V2; it is an auxiliary diagnostic,
not reported as passing. Formal timing disables optional export on both sides.

A3 `Ascend910_9362`, CANN9.3.0.P009. The six trace-off entry objects rebuilt
byte-identically. FULL hash `f3f3ca2524d4783e7c30466dddd8d0103a38d069b59dd8cf65682d908eba64d3`;
lag hash `479748188dc74291d56f3900ca24bc3d1bbd4792e4f1a27d19dc8448d4f0f93b`.
Old DGL object hash `6b92cbe90647294d59ea6e16cc8c0fc2ffc41b09ba9af92fc0a72d2c528784a8`.
All other object/shim hashes are in each result's `loaded_objects` and archive.
The prior strace-confirmed C64 manifest's120 files remain unchanged.

## Fixed-resource complete-forward table

One A3 physical7 (NPU3/Chip1), one context/session, seed20261201, warm2/repeat5,
trace off, attention only. C32 is one MIX task/launch. C64 is the actual three
Prepare/H/Finalize tasks summed **per invocation**, then median. Raw samples,
min/max and wall are in `fixed8-eight-a3-phy7-v3/summary.json` and case JSONs;
no wall value is used below. Varlen cu=[0,T/8,3T/8,T]. Units microseconds.

| H | T | Path | Frozen fixed-resource baseline | Candidate/unchanged route | C64 full | C64/C32 | Candidate/baseline |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
|4|16384|dense GL,16MIX|2013.339|2013.339|2408.232|1.1961|1.000000|
|4|16384|varlen G,16MIX|1801.144|1801.144|2059.578|1.1435|1.000000|
|4|131072|dense DGL,16MIX|16485.791|16485.791|19736.946|1.1972|1.000000|
|4|131072|varlen old,16MIX|14899.322|14899.322|16791.385|1.1270|1.000000|
|8|16384|dense P8C8,16MIX|2959.621|2961.660 lag|3046.739|1.0287|1.000689|
|8|16384|varlen L,20MIX|2615.247|2615.247|2832.964|1.0832|1.000000|
|8|131072|dense P8C8,16MIX|23835.464|23814.864 lag|23992.160|1.0074|0.999136|
|8|131072|varlen old,20MIX|20831.144|20831.144|22443.571|1.0774|1.000000|

Only two H8 dense rows exercise this lag. Six frozen rows are not new lag
gains. The accepted P12 H8 branch remains available and faster; excluding it
here is deliberate fixed-resource attribution, not a regression to the global
private selector. None of8 reaches1.8x.

On A3 physical1, separate valid forward and reverse A/B/A confirm the same
conclusion: long FULL old23829.743 / lag23809.784 / old23816.724; reverse
lag23770.405 / old23784.285 / lag23773.725. Short FULL differences are likewise
small and mixed. Entry-guard/compiler control has no material difference.
No tiny FULL delta is promoted based on these samples.

Matched HO does improve: in that forward batch long19408.892→18616.808us
(-4.08%), short2416.532→2313.693us(-4.26%). H-only is essentially unchanged
(long18153.997→18151.318us). Reverse HO also improves about4%; its H medians
vary between sessions, so no cross-session subtraction or hard bound is used.
HO factors are full-T immutable trusted V2 fields, not a short repeated hot
ring; D/Ccorr/Y/Delta/state are real, never precomputed.

## Actual overlap and its limits

Four-chunk component simulation completed successfully (`Total tick24182`),
with all AIC/AIV lanes,20 MMAD and44 FIX operations. The actual M order is:
D0,E0,Y0,Delta0,D1,E1,O0,Y1,Delta1,D2,E2,O1,Y2,Delta2,
D3,E3,O2,Y3,Delta3,O3. Source-address-qualified intervals show E-M/D-FIX
overlap0.067568us each iteration and O(c-1)-M/D(c)-FIX0.028649us in the
three steady iterations. These are simulator component intervals, not device
busy, full recurrence or full-operator speedup. The component also passed16
V64/V128 pattern combinations against CPU (zero,basis across16 boundaries,
unique encoded,random),9 iterations and serial/asynchronous bytewise checks.

Whole-kernel independent GM trace covers all8 heads, each consumer AIC and
both AIV, consecutive chunks8..11. All6 modes match output/state bytewise.
It validates O chunk=c-1/bank=(c-1)%2 and O issue before current Y, versus
O(c) after current Y in baseline. D/E/O use independent physical banks;
the production object's last-consumer events are reused, not deleted.

Schema1's mark6→7 interval is **excluded** from a wait comparison: lag places
the added D-completion observation inside that interval. It cannot explain
normal MA wait changes. Schema2 records a fresh MTE2_S completion after the
queued VecReady1 wait, reusing the already-consumed private trace event, so
that observation has a specific acquire boundary. Completion observations are
upper bounds and perturb scheduling. Ordinary Replay AIC marks retain issue/
mixed semantics, not old helper-completion semantics. AIV D→Ccorr and
Delta-wait-issue→state MTE3-complete remain meaningful local elapsed ranges.
No cross-core subtraction, summation of overlapped regions or busy claim.

The valid same-chip schema1 plain/trace pair on physical3 shows about2.32%
FULL overhead at16K and0.62% at128K; HO/H overhead is larger. Untraced formal
numbers above are separate. A complete integrated instruction simulator
timeline was not obtained; the component is not presented as one.

## Interpretation and retained routes

Lag successfully removes some output contribution when Prepare is replayed.
It does not remove the real A3 D→GM→Ccorr→GM→Y or Delta→GM→state→GM bridges.
Native AIV local completed ranges remain about26ticks D-wait issue→Ccorr and
43.5–44ticks Delta-wait issue→state MTE3 complete, before/after lag. These
are sampled elapsed values, not sums or hardware lower bounds.

FULL therefore has no proven fixed-resource net benefit in this round.
Preserve lag+HO as a correct private structural checkpoint and exact old DGL
as fixed8 fallback; preserve the accepted9e selector including P12 separately.
Do not call this full A5 alignment or use a local failure to reject all
cross-chunk designs. The alignment matrix explicitly lists the remaining
whole-bridge state gate and Arch22 Vector/UB factor-materialization differences.

Next high-return work should target a **whole Prepare factor stage** at fixed
P8C8, after measuring its true service/ready completion: batch row arithmetic
and temporary lifetime reduction analogous to A5 VF, not P-count scans or
tiny Cast/barrier edits. FULL-HO includes cache/competition and is not pure P
service. The P12 trace is not a substitute for P8 measurements. Score-first
requires actual P8 S1 DMA+M/FIX versus projection-tail evidence. No such new
optimization, doublehead, W/U, state format or public route is implemented here.

## A2 side evidence and invalid batches

A2 is910B3/CANN9.2.0, physical7; never labeled A3. Fixed8 reproduces HO
about4% and no material long FULL gain. The already-running P12 lag side
experiment passes the same10 poison/initial short checks, FULL output/state
and prepared suffixes bytewise. On A2 it improves P12 FULL about3.9–4.2%
and reverse confirms. This is a side observation, not A3 validation/promotion
or proof of fixed8 benefit.

All foreign/unknown PID samples stay invalid: A3 initial physical13 and first
physical10/1 eight-case attempts had actual other-user processes; physical1
accuracy retry failed in pre-kernel TSD/HDC init, not in the kernel. No other
process was stopped, no service/device reset, no password. Final physical7
table uses explicit host monotonic timing windows with conservative2s PID
poll margins; all8 rows have no foreign observation in those windows. Earlier
invalid batches are preserved, never reclassified because a PID disappeared.

Raw local evidence root:
`C:/Users/w00929470/Documents/ChatGPT/flan/outputs/chunk-kda-c32-design/pool-output-lag-20261204/`.
A3 archive `lag-evidence-a3-v3.tar.gz` SHA256
`f9c1592682fd675dd88d63859693b0ec1c4124d53128aaa714d73e0bec9c606d`;
A2 `lag-evidence-a2-v1.tar.gz` SHA256
`78a07ced7b92ad1f6f35bcb318899c96744b0bdf1ece07c44513866464a8eaca`.
Expanded `evidence-a3-v3` contains raw CSV, samples, actual objects/rebuild,
all prior invalid data, C64 manifest, accuracy, decoded traces and component
`visualize_data.bin`/JSON. `tests/report_chunk_kda_c32_fixed8_lag.py` verifies
all6 rebuilt hashes,10 short runs,8 complete rows, raw C64 per-call sums,
forward/reverse pairs and120 manifest files. Final schema2/source supplement
and hash are recorded in the closing addendum.

### Closing source/trace supplement

`fixed8-source-final.tar` contains96 source/tool/reference headers; SHA256
`1de2893981a503575e88ad51fd8402bda463c9477566fe773fa18073a59eae19`.
Local `verified-final.json` rechecks every member against this repository,
the measured objects/raw samples and original C64 manifest. Final trace-off
FULL/lag recompilation remains identical to the two hashes above after the
diagnostic-only change.

Schema2 supplement `lag-evidence-a3-supplement-v1.tar.gz` SHA256
`a9237d8cc3db270466a4489a01f56ed2e7aa5a9ff6e4d158e072c6d514a1f7e7`.
Extract over `evidence-a3-v3`. It contains the exact schema2 source/objects,
current FP64 oracle and original comparator-case source, per-lane raw bins,
decoders' JSON and final rebuilds. Schema2 both trace rows on physical11 are
valid in their timed windows; the long *plain* companion encountered a foreign
process and stays invalid, so it is not used for schema2 overhead estimation.
The earlier physical3 schema1 complete pair is retained for that estimate.

Schema2 output/state are bytewise for all6 modes and all8 heads. Short/long
each decode32 AIC and64 AIV rows per mode. In the long FULL sample, actual
VecReady1 acquire observation is63.5ticks before and after lag; HO is53ticks
before and after. This wait contains local Ccorr/solve rendezvous, not pure
S2. D-wait→Ccorr remains26 and Delta-wait→state-complete44ticks. Lag moves
O issue ahead of current Y (about99ticks separation) and shortens one observed
late state region97→88.5ticks, but these sampled regions do not sum to a
throughput bound. They substantiate the limited conclusion: output moved,
the main bridge/acquire chain did not disappear, and FULL did not net improve.

Reproduce local source/raw verification with an absolute evidence path:

```powershell
python tests/report_chunk_kda_c32_fixed8_lag.py <absolute-evidence-a3-v3> --source-archive <absolute-fixed8-source-final.tar> --source-root <absolute-repo> --output <report.json>
python tests/decode_chunk_kda_c32_fixed8_lag.py <absolute-t16384-zero-trace.json> <absolute-t131072-zero-trace.json>
```

Use `Path.resolve()` for extraction/arguments on Windows; an unnormalized
relative `..` path can exceed Win32's path limit even when its resolved name
fits. No underlying raw file is missing. C64 sums are compared with1e-9us
serialization tolerance only, because builtin float `sum` changed between
Python versions; this does not alter numerical or performance acceptance.

At turn closure no own NPU test/profiler remains running. Fixed8 lag is not
promoted, accepted9e private selection and all exact fallbacks are intact.
The implementation/8-model validation of this variable is closed; full A5
four-chunk alignment and the8×1.8x objective remain open for coordination review.
