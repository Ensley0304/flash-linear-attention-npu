# G5 single-head input stages (fixed cores)

Base4f4949b9, coordinator G4 selection: gl_base_on order0; g_ab_on1;
dgl_ab_on1; H4longvar old_base_off1; dgl_ab_off1; l_ab_on0;
H8longvar old_base_off0. Keys include cfg/order/slots/policy. G3 on/off,
bridge d/g/l, bulk, FastConsumer/output-lag, producer cache/order and mapping
are unchanged. No G2/P12/G6/double-head. Public policy default0.

Completed implementation/evidence is in staged-inputs-results-2026-12-05.md;
the private selection awaits coordinator review. The continuous schema2
diagnostic samples chunks0–16 plus tail (18 slots), not the incomplete older
sparse schema. Actual target has no MTE1_S: diagnostic completion uses the
supported MTE1_MTE2→MTE2_S chain, never changes production events.

## Resources and events

Existing L0A26KiB: AD[0,8),AE[8,16),AK[16,24),small[24,26).
L0B56KiB: state[0,32),Ccorr[32,40),Y0[40,48),Y1[48,56).
L0C128KiB remains E0/E1[0,32),Short[32,64),Delta[64,128).
L1 200KiB, UB180KiB and four GM records unchanged. No extra production event.
Two old8/32KiB L0 paths get controls C0 exact old, C1 slots policy0,
C2 slots policy1/2, never attribute C1/C0 to G5.
The historical H8-long-var fallback has different AIV code from current-source
codegen. An extra C0-source control preserves slots=false/policy0 and separates
that compilation/source lineage from C1 slot and C2 prefetch effects. Current
source controls and C1 have identical AIV code, as do all three policies per
tuple. Production G5 therefore adds no AIV code/spill; raw stack metadata is
retained without interpreting its advertised bound as measured UB usage.

Every A slot owns one M_MTE1 free token and MTE1_M ready token. The existing
MMAD issues ReleaseA after its last input read; future Acquire is on MTE1.
Policy1 next inputs=AD+AE; policy2=AD+AE+AK. H-only skips AE. Preload consumes
free/does LOAD but does not emit ready. Real LoadD adds actual state L0B
after original StateReady, then emits AD ready once; IssueE emits AE ready
once; PreloadKres emits AK ready once. Cold/no-prefetch paths Acquire+LOAD
there. Cached paths skip both Acquire and LOAD, clear that cache after issuing
the real single ready. Hence cached Q does not authorize E on old state.

The sole next prefetch point remains after actual Delta-ready publication
(and current output issue when not lagged), next fullFactor acquire, all next
factor GM→L1 DMA and original GmToL1Ready. All next input LOADs stay after
current Y FIX_MTE1/FIX_MTE2 global L1 exclusion. No new future lease wait
can block current Delta notification. One next job only, no enlarged ring.

EndTask drains every A/state/C free. Unexpected cached inputs are retired by
MTE1_M ready→consume on M→M_MTE1 release before normal free drain, not by
silently clearing a bool. Normal finite-loop tail creates no next lease;
short/no-prefetch/H-only/task reuse must verify that invariant. No additional
SyncAll or every-four-chunk drain. Init/Release allocation count is unchanged.

## Four-chunk executable program

|iteration|cold/current compute|tail independent next input work|state/drain|
|---|---|---|---|
|0|load AD/state, D0; AK0,E0; original Y0/Delta0/O policy|fullFactor1→DMA Q/K/Kres1→LOAD AD1,AE1[,AK1]|actual StateReady0|
|1|cached AD1 plus state1, D1; cached AE1,AK1 when policy2|same for2 after Delta1 notification|StateReady1|
|2|same current2, original O1 if lagged|same for3|StateReady2|
|3|same current3, original O2 or O3|if job4 exists prefetch4, no four-job barrier|StateReady3|
|last|same current; last output fully drains|no future prefetch|StateReady+EndTask free/cached retirement|

Same M pipe remains serial, state recurrence is intact. Only LOAD placement
changes. Policy2 may occupy MTE1 earlier and delay state, so both policies
must be tested; more cache is not assumed faster. A5 operand staging/last-read
concept is borrowed, not its unsupported A3 L0C→UB or UB→L1 route.

## Validation contract

Independent real dual-AIV recursive replay component (trusted prepared factors,
no producer epoch), policies0/1/2, V64/V128 where supported; zero/basis/±0/
unique/random and9+chunks, bytewise outputs/state and sentinels. Capture a
legal four-job MIX three-lane simulator trace if tools complete; failed traces
remain failures/snapshots, not full instructions. Independent GM integrated
trace records current vs cached acquire/load/ready/consume/release, actual
task/chunk identity, next metadata and state completion; formal timing off.
Then64 short/init-equivalent checks, full-T factors/real scores, all8 original
mixed/FP64 contracts and H/HO/FULL paired Task Duration warm2/repeat5, C64
three-task per-call sum. Old Slots=false paths have C0/C1/C2 attribution.
PID/hash/ABI14 and exact G4 selected baselines required. Only at turn end one
handoff; G5 completion does not mean1.8× achieved or G6 started.
