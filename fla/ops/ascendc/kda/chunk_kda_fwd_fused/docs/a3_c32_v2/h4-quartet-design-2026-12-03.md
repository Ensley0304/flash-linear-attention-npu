# H4 dense quartet candidate on a3cfff1a

This is an isolated Arch22 experiment for B1, H=4, K=V=128, T=16384 or
131072, dense BSND, no initial/final state. A new opt-in host flag selects
16 resident MIX groups (4 per head) in one kernel launch. All other cases
stay on the committed a3cfff1a route. The public interface and numerical
threshold are unchanged.
The internal Arch22 fused host represents the dense call as one packed
segment `cu=[0,T]`; the quartet tiling gate requires that exact one-segment
form (`nSeq==1`) and does not select the three-segment varlen path.

## Algebra and work ownership

For a fixed key row and value column, the recurrence is
`Hnext[k,v]=round_bf16(gamma[k]*H[k,v]+Delta[k,v])`. Its value columns
are independent. `D=Kplus@H`, `Ccorr=round_bf16(beta*(V-D))`,
`Y=round_bf16(M@Ccorr)`, `Delta=Kres^T@Y`, and `O=round_bf16(E+A@Y)`
all split by the N/value dimension without changing the K reduction or the
BF16 boundaries. Q/K normalization, gate prefix, six P factors, score and
the 32x32 M/A solve do not depend on value columns and are computed once
per chunk. The two V64 consumers read the same P and M/A but own disjoint
state, D, Ccorr, Delta and output columns. FP64 reference validation is
mandatory because a 64-column MMAD/Fixpipe layout may change rounding.

For head `h`, groups `4h+0/1/2/3` are P-even/C-V0/P-odd/C-V1.
Producer group P-even handles chunks 0,2,4,... and P-odd handles 1,3,5,...;
within each producer group its two AIV lanes alternate ownership of that
group's successive chunks. The nonowner sends one local no-op score flag and
prepares the next chunk of the same parity. The owner computes all 32 factor
rows, publishes the real score flag after both score halves' GM stores,
and publishes factor epochs only after all six factor and metadata stores.
Its AIC computes that chunk's score; the owner AIV solves M/A once. Each
consumer group executes every chunk in order and each of its AIV lanes owns
64 key rows of its V64 state. C0 and C1 each keep their own S7 recurrence.

## GM record and workspace

One shared four-slot ring per head retains the 180 KiB record and 1 KiB
metadata per slot, i.e. `4*181 KiB` per head. Per slot P (48 KiB), M/A
(4 KiB) and Score (4 KiB) are shared. The original V-dependent fields are
partitioned as contiguous V64 halves: Ccorr 4+4 KiB at 52 KiB, D 8+8 KiB
at 68 KiB, Delta 32+32 KiB at 84 KiB, and State 16+16 KiB at 148 KiB.
No field overlaps. Each consumer writes its BF16 output at value offset
0 or 64 with destination row stride `H*128`; the 128-byte half-row offset
is 32-byte aligned. The fixed route's initial and final state are absent;
requests for either take the old route.

The four heads require `4*4*181 KiB = 2,965,504` record/metadata bytes.
With 16 MIX groups there are 32 AIV indices, so the existing 1824-byte
flag reservation per AIV is 58,368 bytes. Add 128 bytes alignment plus
the generated Arch22 workspace prefix. The kernel aligns the flag base
after the four shared head rings, not after eight P/C pair rings. Factor
and solve epochs use existing producer-index entries. Each consumer group
uses its **own** AIV-index entries for FREE, giving two independent FREE
credits per slot/producer lane. No new launch or global chunk barrier.

Each consumer still allocates at most the a3cfff1a 180 KiB UB, 200 KiB L1,
128 KiB L0C, 8 KiB L0A and 32 KiB L0B. V64 cuts its state UB half from
8,192 to 4,096 BF16 elements per AIV lane, Delta from 8,192 to 4,096
FP32, S4/D from 2,048 to 1,024 elements, and MMAD N from 128 to 64.
The existing bank spacing is retained, so no new alias or capacity demand.
Producer resource use is unchanged per group. Sixteen groups fit the
20-AIC/40-AIV target concurrently; the host checks actual core counts.

## Ready, FREE and task edges

For chunk `j`, both consumers wait the factor epoch from P-even or P-odd
according to `j&1`. The producer owner writes both 16-row halves and the
single metadata block before publishing each lane's factor epoch. Each
consumer AIV then loads its beta/gamma half and emits its local VecReady0;
its own AIC waits both before reading shared P and its previous state.
Producer score readiness likewise joins the real owner and no-op lane.
The M/A solve epoch is written after MTE3 completion and read by the
matching lane in **both** consumer groups before their VecReady1.

Consumer C0 and C1 each publish a FREE generation for slot `j` after their
own chunk `j+1` CubeReady1 join. That join implies both local AIV lanes
have advanced past `j` and the AIC has completed the previous-state GM→L1
transfer. Before overwriting slot `j` for `j+4`, the corresponding producer
AIV owner waits **both C0 and C1 FREE entries** for the exact generation.
Thus a faster value half cannot free shared P/Score/M/A while the slower
half still reads it. Producer groups process alternating slots but each
slot's owner AIV lane is stable at `((j/2)&1)` across `j+4`. There are
512 or 4096 chunks; both are multiples of four and nonempty. The first
four slots need no FREE credit; the last prefetch is guarded by
`nextChunk<chunks`. Each consumer's state-ready local flag enforces its
own time recurrence. All 16 groups are resident, so an epoch wait cannot
hold the only physical wave needed to satisfy it.

## Validation gate

Compile the complete single-kernel route first; then run the eight fixed
Python/FP64 cases, including six unchanged fallback cases. Check each route's
BlockNum (quartet H4 dense 16; committed P/C or fixed route elsewhere),
one C32 launch, and same-device full C64 and unmodified a3cfff1a calls.
Archive wheel SHA256, active OPP, device and raw msprof CSV. A probe or
phase timer alone is not an acceptance result.

## A2 implementation and measured checkpoint

The private A2 test copy adds `ascend910b` to the fused op registration;
the public repository does not. Merely packaging the host and source did
not build or select the new fused object. The corrected build produced
`ChunkKdaFwdFused_0540b5fe79b255b6df777e4717c06f12.o` with SHA256
`28a38a65841ddf7be1fcaeb4ae8f536152184b21866e4e47209cc2a9537be64c`.
The installed private wheel SHA256 is
`cf26d418966da179486d344c1efa2019fc5eedf4ce5ae146032106dd61aa1ab3`;
its active OPP layer is `5f8e787a7c4d4dc6926967593e0e2052` in the
private `venv`. A2 Ascend910B3, CANN 9.2.0, Python inputs seed 20261201:
all eight outputs exactly match the previously FP64-checked wheel
`7fdbcd13f91b35a7cbaf8f81bccb56d941974a69dfb4c2569cf4c1ae7b209c8a`;
all have zero nonfinite elements. The H4 dense quartet uses BlockNum 16
and one fused task. The other six cases retain the a3cfff1a P/C route.

The first two A2 smoke runs failed with 507015 because the private A2
registration had not been added and the installed overlay lacked a fused
binary. They are not candidate measurements. The actual V64 implementation
also exposed a `FixpipeParamsV220` N/M interchange in S6: its old
128x128 case concealed the mistake because both dimensions were equal.
The corrected call takes `(Columns, KeyDim, KeyDim, Columns, false)`.

On A2 card 2, same wheel and same input seed, full msprof with one warmup
and two measured calls gives these task-duration medians (microseconds):

| H4 dense | C64 Prepare+FwdH+Finalize | a3c-compatible P/C, quartet off | 2P:2C quartet |
| --- | ---: | ---: | ---: |
| T16384 | 2237.01 | 2851.17 | 2391.03 |
| T131072 | 19076.61 | 22805.49 | 19030.26 |

The quartet reduces the a3c-compatible route's complete task time by
16.1% and 16.6%, respectively, but reaches only 0.94x and 1.00x versus
the complete C64 call, far short of the 1.8x target. The a3c-compatible
comparison uses the same built object with `KDA_A3_C32_H4_QUARTET=0`;
the exact separate a3cfff1a result is recorded below. The first card-0 batch produced
paired dense data, then its parent process was killed; subsequent card-2
H4 T131072 varlen candidate collection failed the post-run exclusive-device
check when another process entered the chip, so that sample is discarded.
Raw logs and CSV are under
`/home/chenlinxin/codex-kda-c32-a3-single-opt/h4_quartet_ac6/`.

## Complete eight-case paired msprof on the second A2 host

The same wheel and fused object were installed into a separate private
venv/OPP on `wys@179.183.2.2`; its active layer is
`a79e9d27dab34232b49f78d3c7f2f0d0`. Physical NPU card 4 / chip 0 is
`Ascend910B3`, health OK, with CANN 9.3.0 (20261021). The Python A2 DEV
shim changes only the guarded device-name route. The profiler checked
device exclusivity before and after every subprocess. It recorded one
warmup and two measured complete forward calls per path; each C32 call
has exactly one `ChunkKdaFwdFused` task and each C64 call has exactly
`Prepare + FwdH + Finalize`.

| Case | C32 complete us | C64 complete us | C64/C32 | C32 BlockNum |
| --- | ---: | ---: | ---: | ---: |
| H4 T16384 dense | 2428.40 | 2263.57 | 0.93x | 16 |
| H4 T131072 dense | 19349.48 | 19120.67 | 0.99x | 16 |
| H8 T16384 dense | 2944.09 | 2909.62 | 0.99x | 16 |
| H8 T131072 dense | 23412.94 | 23493.65 | 1.00x | 16 |
| H4 T16384 three-segment | 1820.28 | 1918.59 | 1.05x | 16 |
| H4 T131072 three-segment | 14550.46 | 16281.58 | 1.12x | 16 |
| H8 T16384 three-segment | 2556.59 | 2728.38 | 1.07x | 20 |
| H8 T131072 three-segment | 20270.94 | 21848.72 | 1.08x | 20 |

The structured summary with raw CSV paths and both measured repetitions
is [h4-quartet-msprof-card4-all8-summary.json](h4-quartet-msprof-card4-all8-summary.json).
No case reaches 1.8x; only the two H4 dense cases exercise the quartet.
On this same card, closing the quartet switch in the same object gives
H4 dense T16384/T131072 2894.618/23233.114 us, whereas quartet gives
2428.399/19349.48 us, an improvement of 16.1%/16.7% over that P/C
route.

For an exact kernel-code comparison, a separate archive of committed
`a3cfff1a` received only the private A2 `AddConfig("ascend910b", config)`
change. Its wheel SHA256 is
`cdad1df8bb3cae38a9b0006670f4c72a11f8e06d6dabbb1c2b2ed4b3ef19ad03`,
its fused object SHA256 is
`e52470c7e138acf2ffd3a5465f3e7f3963623f7f2f165b5c83326c138d17ba93`,
and the measured OPP layer was `68e1c04884224eb8a7af8aba3e7753de`.
On the same A2 card 4/CANN 9.3.0 with the same script, seed, warmup and
repeat, exact a3cfff1a H4 dense T16384/T131072 took 2890.398/23127.0825
us (BlockNum 8). Quartet is 16.0%/16.3% faster than this exact baseline.
The two-case profiler summary is
[h4-quartet-msprof-card4-a3c-exact-h4dense-summary.json](h4-quartet-msprof-card4-a3c-exact-h4dense-summary.json).
The candidate wheel was reinstalled afterwards; the final active OPP layer
is `f1505534d60146449cf3400857f3a6ac`, containing the verified candidate
object SHA256 `28a38a65...`.
