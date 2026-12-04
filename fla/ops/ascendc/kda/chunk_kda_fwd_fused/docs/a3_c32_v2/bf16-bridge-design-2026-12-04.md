# BF16 GM bridges and early scaled-state experiment

Design rules V2; private implementation branch from6069d0ab. Public API/default/C64/CP unchanged.
The user permits BF16 intermediate rounding subject to original model accuracy, not old-bytewise equality.
Targets, seed, input generation, mapping, four GM record offsets,14-argument sync ABI and output lag stay fixed.
Full replay framework and the prior3-B/5-original per-case baseline remain immutable references.

## One variable at a time

1. D_BF16: D=Kplus@state still FP32 L0C; one original ND Fixpipe performs F322BF16
   to GM. AIV reads a separate BF16 staging buffer then casts to original FP32 dLocal;
   original V-D, beta multiplication and BF16 Ccorr remain. No additional launch/Fixpipe/flag.
2. EarlyGamma: only after VecReady1 and original FREE/DDR release, issue Brcb gamma,
   BF16 old-state→FP32 Cast and Mul to scaledState. Wait for true Delta and its MTE2
   completion only before Add→BF16 state. No FMA or changed elementwise order.
   Same dtype must remain bytewise; D_BF16+EarlyGamma must match D_BF16 alone.
3. Delta_BF16: deferred until1/2 evidence; A3-specific precision/bandwidth tradeoff,
   not A5 equivalence (A5 Delta is FP32). Independent flag/checkpoint and long-chain gate.

## Absolute UB half-open byte intervals, each consumer AIV

| Range | Value, producer and last consumer |
| --- | --- |
| [0,16KiB),[16,32KiB) | BF16 old/new state banks; V128 each16KiB, V64 each8KiB; persistent across chunks; S7 Cast and original MTE3 completion before StateReady |
| [32,40KiB) | V prefetch, max4KiB active perlane; consumed S4 before early scaling |
| [40,44KiB) | beta/gamma metadata two banks; gamma64 currentlane floats used by early scaling, never reloaded/released early |
| W+[0,8KiB) | FP32 D atS4; later FP32 Delta max32KiB occupies W+[0,32KiB); no overlap with scaledState |
| W+[8,16KiB) | S4 FP32 work; dead before VecReady1/FREE |
| W+[16,20KiB) | BF16 Ccorr; dead only after existing MTE3_S before VecReady1 |
| W+[20,20.5KiB) | V128 S4 beta broadcast; V64 uses W+[12,12.5KiB); dead before early scaling |
| W+[32,64KiB) | FP32 scaledState, V12832KiB/V64 16KiB; Cast/Mul before Delta; last Add before nextchunk reuse |
| W+[64,66KiB) |64x8 FP32 rowScale, last Mul; disjoint from staging |
| W+[68,72KiB) | independent BF16 D input (V1284KiB/V64 2KiB); MTE2→V gate then Cast; dead beforeS4/FREE |
| W+[68,84KiB) | optional later Delta BF16 input, max16KiB; same staging only after D is consumed; not enabled in phase1/2 |
| W+[104,104KiB+64B) | original sync/zero initialization, never staging |

W=44KiB; total UB180KiB unchanged. Producer UB is private to another group, not counted as consumer scratch.
L1/L0 banks/events unchanged from selected original orB strategy; no new L0 buffer.
D GM reserved[68,84KiB) stays: quartet valuePart0/1 retain independent8KiB reservations,
write effective4KiB each inBF16; ordinary writes8KiB. AIV lane offset uses typed BF16
index lane*16*Columns, not old float byte offset. Ready still queued on PIPE_FIX after the
complete single ND store; cFree after last FIX read, input MTE2_V before expansion.

Full head perchunk logical read+write bridge bytes: D32→16KiB, Ccorr16KiB unchanged,
Delta128KiB unchanged, state64KiB unchanged, total240→224KiB. This is not actual HBM traffic.
EarlyGamma changes no bytes, notifications, math or task mapping; it moves independent V work
into Y/Delta Cube/FIX/GM wait. Last state store completion still gates next projection.

## Accuracy, implementation and experiment gates

Load original generated fixed8 cases from gen_a3_c32_fixed_accuracy.py/template508;
reproduce seed20261201 CPU FP32 draws and raw BF16 q/k/v, FP32 g/beta, original scales.
Use actual installed SingleBenchmarkAccuracyCompare via Python, not ATK task/runner.
Archive comparator binary hash/version and defaults; CPU FP64 golden casts FP32 perexecutor.
Record original and candidate output/state NRMSE/maxabs/nonfinite and original comparator result.
Model cases output_final_state=false: output is contractual gate; exportedFP32 state comparison
is an extra diagnostic with unchanged strictFP32 rule, not silently switched toBF16 tolerances.
EarlyGamma at fixedD type must be bytewise, including nonzero legalinitialstate and wrap.

First device mapping checks D32x128*128x64/128 with zero/basis/unique/random BF16,
then short2/3/5/9chunk and nonzero V128 state, quartet remains original zero-state restriction.
Fixed strategy core original/D/Early/D+Early/original, H4long dense/H8long dense/H8long varlen,
warm2/repeat5 TaskDuration, actual source/object hashes and device/PID guard.
Only after core/bridge-tail evidence run full8 original/D/Early/combined/bestfallback/C64three-task-sum.
Both sides timing attention-only; correctness exports finalstate separately. No relaxed threshold/input.
Sparse independent GM completion observations distinguish issue from real completion; no cross-core
subtraction, elapsed is not busy. Do not repeat token16 D split, doublehead, W/U or barrier sweeps.

Results and retained/reverted cases will be in a separate results document; this is not a pass claim.

## Phase3 independent checkpoint after phase1/2 evidence

65bca37b preserves D/EarlyGamma. Three longH cases pass original output mixed rule;
EarlyGamma is bytewise and core medians improve3.7–5.8%, D+Early4.1–6.5% vsfixedB.
This evidence permits the separate DeltaBF16 experiment; no fusion speedup is inferred.

Delta storage adds a default-false independent template flag. Original reserved GM bytes
and quartet valuePart32KiB reservations are unchanged; BF16 effective128x128=32KiB,
V64each128x64=16KiB. AIVlane64K-row slice uses typed lane*64*Columns element offset.
BF16 staging W+[68,84)KiB is disjoint from FP32 destination W+[0,32), scaledState
W+[32,64), rowScaleW+[64,66), metadata and persistent state. D staging is dead byS4
MTE3 completion before this reuse. MTE2_V precedes separate Cast to d64; Vector RAW
barrier then original Add. No in-place expansion; C-slot remainsFP32 andFIX last-read unchanged.

Configurations l/gl/dl/dgl independently test Delta only, Delta+Early, D+Delta,
and bothBF16+Early. gl==l anddgl==dl must bebytewise, plus originalmodel mixed gate.
Extra long legalnonzero/weak-decay stress is separately labeled (--weak-gate-stress),
never replacing or changing fixed8 inputs/seeds. Formal timing keeps original inputs.
