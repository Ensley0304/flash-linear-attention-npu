# G3 independent Y inputs — complete candidate results

2026-12-05. Base7bc423d3, default-false KDA_C32_INDEPENDENT_Y_INPUTS.
G2 branch82196cc8 remains separate; no G2 epochs/lateKres/init handshake.
Fixed G1 five AB/three old, original maps/d/g/l/slots/bulk/lag retained.
Public/C64/CP unchanged; frozen P12 separate. No G4 or new core allocation.

## Complete implementation and precision

CAV publishes real Ccorr-only VecReady1 after MTE3_S. AIC makes one nonblocking
owner-solve probe after D/E/Oprev; hit transfers M/A to current L1 bank. After
Corr-ready it transfers Ccorr first, then acquires/transfers M/A on a miss.
LoadY retains the real MTE2_MTE1 join before both L0 inputs and MMAD. No duplicate
DMA, changed math, new producer release, workspace or on-chip bank. Original
VecReady0 remains before D; counters15/slot/task generations unchanged.
Exact addresses, FREE proof and four-chunk startup/steady/tail are in design.

30 fresh complete short cases1/2/3/5/9/16/21 chunks, wraps, poison, legal nonzero
initial state, disabled prefetch, plus2 H4/H8 three-segment nonzero task-reset
cases pass FULL/capture/HO/H/Prepare complete output/state/full-T fields bytewise.
All8 model attention original mixed pass; output/state nonfinite0. H8 dense2
fresh direct CPU FP64/mixed; other6 freshly bytewise and matching original
frozen-object CPU/mixed receipts reused. Original auxiliary exported FP32-state
strict mixed failure remains; it is not called a formal state tolerance pass.
No ATK runner, input or tolerance changes. Quartet nonzero init not extended.

## Same A3 complete forward

Ascend910_9362, CANN9.3.0.P009, physical7=card3 Chip1. G1/G3/G1 and separate
reverse G3/G1/G3, warm2/repeat5, trace-off O2, attention-only on all sides.
C32one MIX task/launch, C64 per-call ordered Prepare/H/Finalize sum,5 formal
calls from7 complete triples. PID/ancestry guards valid. Wall is separate.

|Case|G1 us|G3 us|G1 bracket us|reduction %|C64 full us|C64/G3|choice for review|
|---|---:|---:|---:|---:|---:|---:|---|
|h4-t16384-dense-gl_base|2024.820|1970.440|2024.040|+2.686|2436.352|1.2365|G3 proposed|
|h4-t16384-varlen-g_ab|1650.927|1616.368|1652.567|+2.093|2027.560|1.2544|G3 proposed|
|h4-t131072-dense-dgl_ab|15830.943|15341.793|15828.564|+3.090|19778.805|1.2892|G3 proposed|
|h4-t131072-varlen-old_base|14905.282|14962.881|14926.822|-0.386|16811.724|1.1236|G1 retained|
|h8-t16384-dense-dgl_ab|2630.808|2626.907|2631.708|+0.148|3054.379|1.1627|G1 retained|
|h8-t16384-varlen-l_ab|2377.153|2290.975|2378.952|+3.625|2859.142|1.2480|G3 proposed|
|h8-t131072-dense-dgl_ab|21068.099|21058.219|21072.819|+0.047|24060.980|1.1426|G1 retained|
|h8-t131072-varlen-old_base|20826.104|20818.044|20838.764|+0.039|22173.577|1.0651|G1 retained|

|Reverse case|G3 us|G1 us|G3 bracket us|G3/G1|
|---|---:|---:|---:|---:|
|h4-t16384-dense-gl_base|1978.421|2033.940|1978.120|0.972704|
|h4-t16384-varlen-g_ab|1617.108|1646.927|1617.848|0.981894|
|h4-t131072-dense-dgl_ab|15292.495|15833.863|15297.215|0.965809|
|h8-t16384-varlen-l_ab|2328.593|2438.632|2328.913|0.954877|

|Case|G1 H|G3 H|G1 HO|G3 HO|
|---|---:|---:|---:|---:|
|h4-t16384-dense-gl_base|1826.464|1826.044|1897.483|1822.344|
|h4-t16384-varlen-g_ab|1482.151|1479.750|1594.528|1536.509|
|h4-t131072-dense-dgl_ab|14930.081|14514.870|15393.212|14469.271|
|h4-t131072-varlen-old_base|13222.396|12852.783|14441.892|13726.486|
|h8-t16384-dense-dgl_ab|2273.314|2238.055|2458.810|2335.054|
|h8-t16384-varlen-l_ab|2165.576|2127.698|2321.413|2210.216|
|h8-t131072-dense-dgl_ab|18459.171|17861.544|19702.986|18640.808|
|h8-t131072-varlen-old_base|18829.004|18308.995|20635.607|19642.948|

The four repeated FULL gains are proposed as private per-case choices, pending
coordinator code/evidence review; no public route promotion. Other4 remain
exact G1, including noise-sized H8dense and longvar. Every1.8x target remains
open. H/HO retain full-T unique readonly factors, idle P groups and identical
consumer mapping. Their gains are not extrapolated to FULL or called a pure
Prepare cost. H8 longdense replay H improves about3.2% while FULL is unchanged,
consistent with remaining online supply/competition; this alone does not
identify a unique busy bottleneck.

## Completion-observed mechanism, scope and fixture correction

Independent GM tail,1024B frame per(seq,head,group,lane,chunk),9 sparse samples
0–3/8–11/tail. Output/state/full-T and resident ring last-task prepared fields
remain bytewise in12 datasets: G1-control2, natural short3/long3, two delayed
order fixtures each V64/V128. All observed times are local issue/completion
upper bounds with perturbation, never cross-core subtractions or busy bounds.
MTE2_S is added only under KDA_G3_TRACE and only sampled, not production timing.

Forced solve: hold actual S2 publication after its GM writes;8/8 per V64/V128
Ccorr DMA completion observations still see old solve epoch. Forced Corr: hold
true CAV Corr-ready; allow solve to settle before the one AIC probe;8/8 per
V64/V128 M/A DMA completions see at least one real Corr publication marker0.
Markers are unique GM trace fields before actual local ready send, not forged
math readiness. Y always retains real input join. Delayed input timestamps are
not used for production performance. v2 Corr fixture only gave3/8 H4 early
hits because its probe preceded solve; it is excluded as order-proof evidence,
not relabeled a kernel precision failure. v3 explicitly widens both fixture
windows. Natural traces are not replaced by these artificial delays.

The G1-control trace observes current solve at post-D/E and actual Ccorr-store
boundaries without moving the old join. Current natural long trace contains
real early M/A completions before both Corr notifications; raw words retain
coords/bank/epoch so no clock calibration is assumed. An integrated complete
instruction simulator graph and a new G3 component instruction bin are NOT
collected. This round's actual overlap proof is independent GM completion plus
real pipeline fences in complete kernels. Unchanged ND→NZ/LoadY layouts reuse
G1 validated component geometry; fresh full-kernel two-order gates validate
changed scheduling, not a newly invented matrix layout.

## Reproduction and provenance

Remote private /data/codex-kda-c32-g3-20261205; local outputs/chunk-kda-c32-design/
independent-y-g3-20261205. No wheel/OPP/environment installation. Explicit14-arg
sync-base shim and actual loaded .o/shim paths/hashes in each receipt.
Build: G3_BUILD_DIR=g3-v1 bash tests/compile/build_c32_g3.sh (25 parallel TUs).
Trace: G3_EXTRA_FLAGS=-DKDA_G3_TRACE. Diagnostic-only KDA_G3_DELAY_SOLVE or
KDA_G3_DELAY_CORR, and control G3_INDEPENDENT_Y=false. Source/rebuild manifests
and original raw CSV/JSON/PID samples are archived separately. Formal scope
exportfalse; correctness state export separate.

Offline report_chunk_kda_c32_g3.py recalculates original eight forward/four
reverse rows, raw C64 triples and hashes. decode_chunk_kda_c32_g3.py checks
12 frame sets and both true completion/order proofs. Final selection/artifact
JSON records hashes without self-reference. No G4 started. At handoff no
own remote work remains; coordinator reviews before the next roadmap stage.
