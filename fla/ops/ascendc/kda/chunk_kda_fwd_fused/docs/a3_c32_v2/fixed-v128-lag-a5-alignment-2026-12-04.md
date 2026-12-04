# Fixed V128 lag: A5 comparison and lifecycle review

Rules V2. Parent9e982f0d; mathematical basis9afa2b23 plus validated DGL/B.
This is a private opt-in, no public/C64/CP route changes. Target H8 dense
T16384/131072 uses exactly the original16 MIX, P=2h/C=2h+1. H4 quartet and
six unaffected routes keep their own frozen mappings. P12 remains a side
baseline. Neither additional producer groups nor their performance count as
intra-core alignment. One head per consumer; no double-head scheduling.

## Source-backed alignment matrix

Paths below are relative to `op_kernel/`; A5 is the real
`arch35/chunk_kda_fwd_fused/`, not an affine-probe or standalone W/U kernel.
Line numbers describe this snapshot and should be checked with its hash.

| Mechanism | A5 source | V2 source | Status and exact limitation |
| --- | --- | --- | --- |
| Same-head four C32 chunks per scheduling group | common.h32; matmul.h1587–1643, vec.h4085–4122 | arch22/pc.h chunk loop, owned preparation around733–813 | Partial. V2 has continuous per-chunk staged queue, not A5's complete statically unrolled four-chunk stage order. No claim of full replication. |
| One task/head, drain before switching | matmul.h1647–1686; vec.h4126–4175 | pc.h BeginTask/EndTask and task-done drain | Implemented concept; physical MIX roles differ: V2 P/C are separate fixed groups. |
| Two AIV prepare adjacent whole chunks | vec.h605–606; vec_prepare_g3 and prepare-pair wrapper | pc.h733 owner lane=chunk parity, peer prepares next; S1 next not waiting for prior S2 at456 | Implemented in the existing baseline; not a new optimization in this patch. |
| Prepare load/normalize/score/projection/inverse overlap | A5 separate vec stages4086–4120 and matmul input/score stages | PcPrepareOwnedFactors at78; producer branches733–945 | Partial. Current factor stage is a sequence of Arch22 vector API calls with UB temporaries, not an A5 VF register program. Score0/projection0/score1 order is unchanged. |
| Independent L0 input slots and last-reader release | A5 per-stage Load/MMAD/FIX, matmul.h1589–1642 | slots.h76–89,168–315 | Implemented B, real26KiB L0A/56KiB L0B/128KiB L0C, event ownership; addresses alone are not proof of whole-operator overlap. |
| E kept FP32 L0C, Y rounded BF16 and kept L1 | matmul.h303–329,499–504 | slots.h202–254,285–315 | Already implemented before this patch. |
| D transfer rounding | matmul.h489–496, BF16 direct L0C→UB | slots.h168–189; pc.h D staging | DGL BF16 FIX boundary agrees in dtype; V2 still writes/reads real GM. |
| Delta transfer and state update | matmul.h507–512 uses FP32 direct UB; vec.h2945–3041,3166–3212 | slots.h257–283; pc.h1100–1235 | Different: DGL Delta is BF16 GM compromise, state update FP32 Mul/Add then BF16. A5 direct transfer cannot be copied to A3. |
| Early gamma×old-state | A5 vec_iter_half register computation | pc.h1100–1119, later Add/Cast/store | Implemented and bytewise-proved earlier; not new. |
| Output decoupled from current state chain | A5 matmul.h321–329/stage interleaving and vec output stages | pc.h525–551,603–634; new fixed8 entry | This patch completes V128 O(c-1), startup and final drain. Previously the dormant branch only handled64 columns. |
| Partial/final state and per-tile transfers | A5 vec_iter_half part_id, state_k_half/value_dim addressing; ub_to_l1_s1 at3268 | V2 whole Delta→two AIV state halves→whole StateReady | Not implemented as equivalent A5 granularity. `partial/final` is not an independent time chunk, and must not be mistaken for free removal of recurrence dependencies. |
| L0C→UB and UB→L1 | A5 direct FIX dualDst and direct UB→L1 | V2 GM bridges | Hardware cannot directly port these paths to supported A3 APIs. This does not prove every possible A3 schedule has reached a hard lower bound. |

## V128 physical bank ownership

All half-open ranges in KiB; offsets unchanged from accepted B.

| Memory | Region | Last consumer / safe reuse |
| --- | --- | --- |
| L0A | D[0,8), E[8,16), Kres[16,24), M/A[24,26) | Each has M_MTE1 token after last MMAD input read; next load consumes token. Small M/A is shared serially by O then Y. |
| L0B | state[0,32), Ccorr[32,40), Y0[40,48), Y1[48,56) | E retires the state input; current Y feeds Delta and later O. Y(c) is not overwritten by Y(c+2) until O(c)'s M pipeline read has retired. |
| L0C | E0[0,16), E1[16,32), D[32,48), Yshort[48,64), Delta[64,128) | E bank stays live through O MMAD+FIX; CE bank FIX_M is consumed by next E(c+2). Delta remains single-buffered. |
| L1 | A[100,102)/[102,104), Y[120,128)/[128,136) | A(c) and Y(c) held for O(c) at next chunk. MTE2 and Y FIX cannot cross unresolved global L1 exclusion. |
| L1 | state[136,168)/[168,200) | Real GM updated-state load; next D still waits full StateReady. Factor banks retain original offsets/lifetimes. |
| UB | Existing per-consumer state, Ccorr/Delta/scaled-state scratch | No additional UB allocation or alias change. BF16 D/Delta and FP32 Mul/Add/Cast order unchanged. |
| GM | Four180KiB payloads plus four1KiB metadata records/head | Existing FREE leases: delayed O only uses retained L1/L0, not old GM factor/M/A. State read completed before D-ready. No early write/ready publication. |

FREE(c-1) remains at current Ccorr/M-A publication. Producer only overwrites
its score/factor/M/A/meta fields; old fields have completed DMA. Consumer state
and Delta ownership are unchanged. Delta-ready is a PIPE_FIX notification
queued after complete Delta FIX; AIV cannot consume before its actual finish.
StateReady remains after both real state MTE3 halves. Task EndTask consumes
all live M/FIX/free tokens before next sequence/head binding.

## Four-chunk launch order, no new barrier between groups of four

P AIV owner parity and C state dependencies below are per same head. P and C
are concurrent groups; this table is causal issue order, not measured time.

| Iteration | P lanes / P AIC | C AIC ordered issues | C AIV and final consumers |
| --- | --- | --- | --- |
| Fill c0 | owner0 S0(0), lane1 S0(1); S1(0), then S1(1) while owner0 S2(0) | real initial-state load→D0→E0; no O(-1); Ccorr0/M0 acquire→Y0→Delta0; no O0 | Ccorr0→VecReady1; gamma0×oldstate; wait actual Delta0→state1 MTE3→StateReady0 |
| c1 | owner1 S2(1), lane0 S0(2); score1 is released without waiting for S2(0) | wait state1/factors1→D1→E1→O0(E0/A0/Y0); then Ccorr1/M1→Y1→Delta1 | StateReady1 after Delta1+state update; O0 frees E0 and last Y0 read; FREE0 unchanged |
| c2 | owner0 S2(2), lane1 S0(3); S1(3) can overlap S2(2) | D2/E2 reuse retired E0/state inputs→O1; then Y2/Delta2 | Correctness requires E0 FIX retirement before E2; O1 retains bank1 until this iteration |
| c3 | owner1 S2(3), lane0 S0(4) if valid | D3/E3→O2→Y3→Delta3 | Whole state4 still required before D4; no fictitious partial-state overlap |
| Tail if c3 is last | No nonexistent next S0/S1/S2; pending score/solve notifications drained | O2 above, then final O3; EndTask retires both E output banks and inputs | Last state and optional final-state export complete; task-done/free protocol drained before next task |

At steady c, O(c-1) is issued after independent D/E(c) and before Ccorr/M-A
acquire, so it can occupy part of their readiness window. Same M pipe MMADs
remain ordered. This does not by itself shorten S0 production service, nor
remove D→GM→Ccorr→GM→Y or Delta→GM→state→GM→next D.

## Validation scope and attribution

Scheduling changes are same dtype and must be bytewise. The component probe
uses real MMAD/FIX and four or more independent supplied matrix sets, validates
both V64/V128 against CPU, and has no recurrent state: its instruction trace
proves component issue/retirement only. Whole-kernel sparse trace records
consecutive chunks8..11 and all8 heads in private unique GM, validates output
and final state, records actual slot/generation and completion-observed upper
bounds. Full and component timelines are not interchangeable.

Formal before/after: same A3 chip, original DGL / fixed8 control / lag / fixed8
control / original DGL, warm2/repeat5, reverse confirmation, attention-only.
Eight-case table includes frozen six exact fallbacks and C64's three tasks
summed per actual call, not sum of individual medians. P12 side diagnostics
and A2 measurements are labeled separately. No result here asserts1.8x or
complete A5 four-chunk alignment. Numerical and timing results go into the
companion final result record after raw CSV/hash/PID validation.
