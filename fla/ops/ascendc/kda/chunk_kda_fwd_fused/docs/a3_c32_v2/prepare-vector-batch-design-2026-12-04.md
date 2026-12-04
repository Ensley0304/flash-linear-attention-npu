# Fixed-resource Prepare factor-stage batching

Rules V2; parent acd0c70b. Private compile-time switches default false. Fixed
H8 P8+C8/16MIX, H4 quartet and varlen mappings unchanged; P12 frozen side
baseline. No public/CP/C64 route, formula, dtype or extra launch. Original
mixed output gates, exact reference seeds and optional-state timing scope
remain. Goal8 cases >=1.8x C64 full still open. No double-head, score-first,
producer-count scan or O-notification variable mixed into A/B.

G1 is the only stage implemented here. Follow the coordinator's fixed-core
roadmap at `outputs/chunk-kda-c32-design/a5-c32-fixed-core-pipeline-roadmap-20261204.md`
(outside this repository), its tracker JSON and source manifest. G2 operand
ready/late-Kres, G3 independent M/A DMA, G4 complete score-first, G5 full four
chunk staging and G6 segmented state are not implemented by this change.
Final results and precision scope: `prepare-vector-batch-results-2026-12-04.md`.

## Mechanism and gate

Evidence motivating the candidate is the accepted fixed8 lag round: HO about
4% faster but FULL not, and real VecReady1/bridge completion chain remains.
FULL-HO is not pure P time and P12 service numbers are not P8 evidence. Before
accepting the optimization, collect the fixed8 producer's actual phase
completion with both even/odd whole-chunk owners. Sparse trace samples8/9 and
128/129, independent producer records, no altered mathematical buffers.
Norm VectorDone and S2 V_S, score/MA MTE3_S and actual S1 FIX_S are explicit
observed completions. Local elapsed only, fences perturb; never summed as a
hardware lower bound. Trace-off objects are the formal timing target.

A: each16-row half loads Q and K to distinct adjacent BF16 raw tiles, then
normalizes their concatenated32 rows. Exactly the existing per-row Cast,
Mul,squares[0:64]+squares[64:128],WholeReduceSum64,epsilon,Sqrt,Div and
FP32 scale. No cross-Q/K reduction, FMA, BF16 intermediate or output reorder.
Old two16 calls and new32 call retain the same row128-element stride. Two
DataCopy transfers still move the same bytes, but remove a raw-alias V_MTE2
edge and halve complete normalization API sequences. Brcb repeat4 produces
32*8 FP32 block coefficients; rstd/ones remain64 FP32 each.

B: each matrix/vector row difference uses two64-element masks,16 repeats,
matrix dst/src repeat stride16 and constant-vector repeat stride0 (32-byte
units). Normal prefix-anchor and reverse anchor-prefix/last-prefix preserve
operand order. Three16-row subtractions per half:48 calls→6, whole chunk
96→12. Existing Exp/Mul/scale/BF16 casts and PIPE_V dependencies unchanged.
No increased GM bytes or buffer. This batches the whole factor stage; it does
not claim Arch22 has A5 register-VF capability or fewer actual hardware
instructions solely because a C++ call count falls.

## UB ownership and last consumers (W=44KiB)

Half-open KiB ranges relative W, total UB remains180KiB:

| Object | A layout | Last read / reuse |
| --- | --- | --- |
| squares32 |[0,16)|Normalization WholeReduceSum; later S2 same lane only after factor writes/score wait. No same-lane S0/S2 asynchronous lifetime overlap. |
| gate scratch |[16,32)|Gate activation/metadata before normalization; remains disjoint from squares. |
| qNorm/kNorm FP32 |[32,40)/[40,48)|Score and projection BF16 factors; both output writes complete before next half reuses. |
| six BF16 factors |[48,72)|Existing GM stores; original MTE3_S completion retained before reuse. |
| exponent/product FP32 |[72,80)/[80,88)|Existing Exp/Mul/Cast PIPE_V sequence. |
| raw Q/K BF16 |[88,92)/[92,96)|Both GM DMAs finish MTE2_V before normalization; input read ends before any later reuse. |
| old squares16 |[92,100) in baseline only|A uses this range partly as K raw; old function/scratch not concurrently called. |
| rstd/ones |[100,100.25)/[100.25,100.5)|32 active rows fit existing64-element capacity. |
| blocks32 FP32 |[100.5,101.5)|Covers dead dtBias[101,101.5), not aLog at101.5. Gate/metadata last reads retire on PIPE_V before normalization. Next gate DMA follows final MTE3_S completion. |
| prefix |[116,132)|Both half factor calls consume; original storage unchanged. |
| metadata |outside W,40..44KiB|beta/gamma/last/anchor existing two banks; no changes. |
| sync/dump |existing W+104 and W+132|No change; squares/raw/blocks do not alias them. |

S2 reads/writes W[0,60) and M/A output W[60,64), but calls occur after this
producer lane's full S0. Prior S2's MA GM writes and their MTE3_S retirement
precede the next S0. The other AIV uses private UB, so its S2 may overlap this
lane's S0 without alias. No new cross-lane exchange or flag. A's32-row squares
does not introduce a score-first norm0 cache. New B Sub reads only readonly
prefix/anchor/last and writes disjoint exponent columns; existing PIPE_V
before Exp closes both halves.

## Implementation/validation sequence

1. Baseline/A/B/A+B private component and fixed8 FULL binaries separate,
   switches recorded and true rebuilt/loaded hashes verified. Defaults frozen.
2. Standalone device component with actual180KiB UB/strided heads, both row
   halves and both local lanes:zero,basis across16/64/128 boundaries,unique,
   random,Q/K different signs/amplitudes and finite legal extremes. Compare
   Q/K FP32 normalization, all6 BF16 factors and metadata bytewise to baseline;
   CPU normalization/layout diagnostics separately. Real stage benchmark is
   diagnostic, not complete-kernel acceptance.
3. Complete fixed8 short1/2/3/5/9 chunks, zero/nonzero initial state and poison;
   six prepared factors/scores/M-A and full output/state bytewise. Correctness
   checks run before formal samples; preserve raw failed gates if any.
4. Same healthy A3 chip, warm2/repeat5, trace-off fixed8 old/A/B/AB/old and
   reverse confirmation. Stage service and actual-ready trace separate.
   A cannot disqualify B or AB without implementation/evidence. Stable small
   gain may be retained. No fixed8 core percentage extrapolation into FULL.
5. A/B/AB positive FULL →eight fixed model output mixed/FP64, C32 oneMIX,
   C64 actual three tasks summed per invocation, same scope/seed/chip, six
   unaffected routes exact fallback. Auxiliary FP32 state strict mixed remains
   separate. If service improves, test lag stacking as a separate variable.

Target SDK source signature: P009 basic_api/kernel_operator_vec_binary_intf.h
Sub(mask,repeatTimes,BinaryRepeatParams); Brcb(maskless repeat,BrcbRepeatParams).
16/32 repeats are below255; all offsets32-byte aligned. Record actual SDK and
component evidence with the results. No unsupported UB↔L1/L0C direct path.

## Fixed-resource bookkeeping

| Model route | MIX | P/C | Consumer value width | Longest sequential chunk work atT128K |
| --- | ---: | --- | ---: | --- |
|H4 dense quartet|16|8/8,2P+2C per head|64|4096/consumer|
|H8 dense native|16|8/8,1P+1C per head|128|4096/consumer|
|H4 three-segment varlen|16|8/8 pairs|128|four2560,four1536|
|H8 three-segment varlen|20|10/10 pairs|128|four3584,six3072|

T16K longest work scales by1/8. H8 does not automatically gain consumers
because it has more heads; H4's quartet cannot be copied to H8 within20MIX
(it would require32). Fixed-resource candidate and accepted best-selection
(including P12 side route) are separate tables. Varlen speedup-ratio changes
also depend on C64 denominator; report absolute full-call time and mapping,
not only a ratio or an assumed head/sequence parallelism change.

Static A per16token Q/K pair reduces normalization high-level API sequences
22→11 and corresponding PIPE_V boundaries20→10. Across a full chunk this
is44→22 and40→20. It removes two V_MTE2 and two MTE2_V set/wait pairs per
chunk, with the same twoQ/twoK strided DMAs and identical bytes. B's96→12
Sub calls retains the same total element arithmetic. These are source-level
counts, not a claim of hardware instruction counts or a measured gain.
