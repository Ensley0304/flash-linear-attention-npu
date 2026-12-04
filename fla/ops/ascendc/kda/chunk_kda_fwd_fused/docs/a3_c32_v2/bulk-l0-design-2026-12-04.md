# Bulk L1→L0, experiment A

Base `5e7546ad`, branch `codex/kda-c32-bulk-l0-a3`. Only copy granularity
changes; helper templates default BulkCopy=false. Private replay entry enables
the policy. No group, tile, address allocation, MMAD dimensions/order, Fixpipe,
barrier, ready/free or BF16/FP32 boundary changes. No double-head or slot pipeline.

For a 16x16 BF16 fractal `F=256` elements:

| operand | old source/destination fractal index | bulk repeats |
| --- | --- | --- |
| D/Y left MxK | src=k*(M/16)+m, dst=m*(K/16)+k, no inner transpose | outer m; repeat K/16, srcStride=M/16, dstGap=0 |
| D/Y/Delta right KxN | src=n*(K/16)+k, dst=k*(N/16)+n, inner transpose | outer k; repeat N/16, srcStride=K/16, dstGap=0, ifTranspose=true |
| Delta left (Kres transpose) | src=dst=j across 16 contiguous fractals, inner transpose | repeat16, srcStride=1, dstGap=0, ifTranspose=true |

This uses the same LoadData2D transpose primitive as P009 CATLASS AtlasA2
TileCopyTla zN→nZ B. Source reference is the read-only CATLASS tree in
`/data/codex-kda-c32-fwdh-first/repo/third_party/catlass/`.
Full-fractal addresses are 512B aligned; repeat≤16, srcStride≤8, gap=0.
D source and destination each cover exactly M*K and K*N elements. Y has K32;
Delta A is 128x32 after transpose. Max L0A8KiB/L0B32KiB/L0C128KiB remain unchanged.
MTE2_MTE1, MTE1_M, M_MTE1 and FIX completion remain in their original locations;
input slots are not reloaded until the old helper has returned.

Source API calls D V128 80→10, V64 48→10; Y 20/12→4; Delta24/16→3.
These are hypotheses for dynamic instruction emission, not measured instruction
counts. IR/disassembly must establish emitted instructions/repeats and loops.

Gates: independent AIC probe D/Y/Delta at N64/128 with zero, boundary basis,
unique increasing BF16 bit codes and random dyadic BF16; old/new bitwise and CPU
comparison. Y is observed via unchanged identity Delta. Then H nonzero-initial
2/3/5/9 chunk checks and full-T immutable factors, followed by H-only A/B/A on
H8T128 dense, H4T128 dense and H8T128 three-segment varlen. All performance
uses attention-only scope, warm2/repeat5, same healthy A3 chip, no trace. Only
credible H benefit advances to FULL/HO and eight-case FP64/full-C64 pairing.

## Observed layout/instruction gate

All 24 matrix/pattern combinations pass on A3 Phy-ID15. Old/new outputs are
bitwise equal; CPU comparison has zero error except the two Delta unique-code
cases (FP32 CPU accumulation differences, maxabs 7.28e-12/4.77e-7 for N64/128).
There are no nonfinite outputs. Each D check also preserves its output canary.

P009 llvm-objdump of each fixed-shape probe confirms actual static instruction
sites (the fixed loops are unrolled; these are not counts of C++ wrapper calls):

| operation | V64 old/new LOAD instructions | V128 old/new LOAD instructions |
| --- | --- | --- |
| D | 48 / 10 | 80 / 10 |
| Y | 12 / 4 | 20 / 4 |
| Delta | 16 / 3 | 24 / 3 |

The Y observable probe additionally runs the unchanged identity Delta, adding
16/24 LOAD instructions to both sides; raw disassembly therefore shows 28/20
for V64 and 44/28 for V128. MMAD dimensions/count/order and all Fixpipe calls
remain unchanged. This is a layout/instruction result, not a core speedup.

Exact fractal maxima: D A src/dst15 (8KiB); D B src/dst31 or63
(16/32KiB); Y A3 (2KiB), Y B7 or15 (4/8KiB); Delta A15 (8KiB).
Every source and destination last byte is inside the original allocation.
The L1 factor/state offsets and live ranges are unchanged.

The private direct launch required an independent initialization correction:
see [explicit sync base](replay-explicit-sync-base-2026-12-04.md). Both old/new
core timing entries use that same correction; original 13-argument objects
remain immutable. No synchronization is removed or moved for BulkCopy.
