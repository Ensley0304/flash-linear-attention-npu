# Native Gamma/Y/L1 state: one-row 1.5 milestone

All implementations are private raw-input FULL kernels, no public route change.
`archive.json` hashes the raw extraction; the complete object/source/context/profile
archive is outputs/kda-c32-autonomous/round-native-resident/native-resident-v1-v4-evidence.tar.gz
(SHA dcaaf939e6f7069b265c464d876f043ec8851d3e6fbc3a1efd6bdca1241b4dea).
The source snapshots and object hashes in each build are authoritative; current
experimental headers may contain later opt-in branches. Exact V4 main header and
builder are also retained in v4-exact-source. Every native build snapshots .inc dependencies.

V1 incorrectly loaded the W/U D scratch as Kplus. A zero-state single-chunk test
passed because D was zero; that result is explicitly insufficient and not accepted.
V2 fixes Kplus, passes 672-token slot reuse and original H4/H8 short model CPU FP64,
original mixed, poison and finite checks. NRMSE is .0041566629103 / .0042649778066.
Auxiliary strict FP32 final-state results remain separate, not a full interface pass.
Actual final resident Gamma matrices match metadata BF16 diagonal byte-for-byte.
Two actual NPU compact outputs/state/workspace and input hashes are in the archive.

V2 H4 Task median1856.703us versus full C64 call-sum2417.971us =1.302293x;
G5 brackets1973.240/1973.620us. H8 V2=2007.560us versus C64=3051.439us =1.519974x.
V3 H4 two value bands is bit-exact to V2 but no gain: V2/V3/V2 medians
1836.684/1858.403/1818.643us. Do not adopt that partition.

V4 H8 uses one full Y L0C->L1 Fix instead of eight column calls. It is bit-exact
to V2, and fresh original FP64/mixed passes. G5/V4/G5 medians
2523.690/1994.080/2522.730us; complete C64=3053.899us =>1.531483x.
Reverse V4/G5/V4=2001.020/2538.929/2001.600us; complete C64=3038.219us
=>1.518335x and1.517895x. All five collections' padded PID guards pass.
This is one H8 short dense 1.5 milestone, not eight-row acceptance or a 1.8 result.
Profiling precision=null; correctness is the separately saved fresh result.

V5 is diagnostic only, bit-exact to V4. Its Corr wait adds MTE2_S, so local cycle
spans are not production lower bounds. H8 consumer Cube elapsed98214..98798 cycles;
factor waits6532..7734, Gamma10799..13722, solve27081..37361,
Corr-retirement24056..32465. Producer Vector free-lease waits are small compared
with total. These motivate reducing online Gamma formation; no cross-core clocks
were subtracted and no local spans were added into a chip runtime.

Original long/varlen and final ATK have not passed for this family. G5 remains
the public fallback. Later packed-Gamma and varlen work must be verified separately.
