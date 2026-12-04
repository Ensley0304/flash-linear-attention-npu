# G4 score/inverse/projection ordering: implementation contract

Basec41db10b. G3 enabled only H4 shortdense/shortvar/longdense,H8shortvar;
dgl_ab therefore has separate G3-on/off objects. Other four exact G1.
Private integer KDA_C32_SCORE_ORDER=0(default)/1(A)/2(B). No G2 protocol,
new cores, workspace, math, normalization, gate or inverse algorithm.

Implementation and device validation are closed in
`score-order-results-2026-12-05.md`; selection remains private and subject to
coordinator review. This file records the design contract, not a claim that
the full A5 same-MIX pipeline has been ported.

## Exact resource and last-use audit

|Physical UB bytes per producer lane|dtype/content|write→last read / reuse|
|---|---|---|
|0–8192,8192–16384|FP32 Q0/K0 cache|score0→projection0; next job after projection|
|16384–24576,24576–32768|FP32 Q1/K1 cache,B only|score1→post-S2 projection1|
|32768–40960 VUb|unused producer|consumer role1 only|
|40960–45056 MetadataUb|two metadata banks|Gate→S2 beta/projection last/GM copy|
|Work+0–16KiB|batch squares/S2 scores/inverse|norm→cache before S2 overwrites|
|Work+16–32KiB|gate scratch/S2 gather/index|Gate finished before scores/S2|
|Work+32–48KiB|Q/K norm|score/cache; A norm1 also projection1|
|Work+48–72KiB|six BF16 factors; S2 M/A at+60/+62|score GM retirement; S2 GM retirement before projection|
|Work+72–88KiB|FP32 exponent/product|per half score/projection, no persistent values|
|Work+88–96KiB|raw Q/K|norm last read before next raw load|
|Work+100–104KiB|reduce/gate scalar temps|Gate before norm, no cache overlap|
|Work+104KiB|zero/syncUB|init/IBWait; outside cache|
|Work+116–132KiB|full prefix|Gate→both projection halves; never overwritten by S2|

StateUb accesses in PC initialize/update/export are role1 guarded. role0
cache is private physical UB, not shared with consumer. Replay skips producer;
Capture/Prepare uses producer cache but its byte-transfer scratch is Work0.
No public RunFixed layout changed. UB stays180KiB. Consumer L1/L0 unchanged.

P009 actual interface kernel_operator_data_copy_intf.h:214/221 has Copy level0;
dav_c220/kernel_operator_data_copy_impl.h:354–375 lowers sizeof(T)==4 to uint32
vcopy. Cache uses ReinterpretCast<uint32_t>,mask64,repeat32,strides1/1/8/8,
two8KiB disjoint copies,32B-aligned; PIPE_V completes last copy before Work
norm overwrite/S2. No Adds0/cast/recomputed norm. ±0/raw uint8 gate required.

## Orders, ownership, startup/steady/tail

A: Gate,half0 norm/score/cache16KiB,half1 norm/score(no cache),score-ready,
projection0(cache),projection1(live Work),metadata/fullFactor,originalS2.
B: Gate,half0 norm/score/cache,half1 norm/score/cache,score-ready,metadata GM,
pending retained; wait S1→S2→M/A MTE3_S→solve epoch→projection0/1(cache)
→fullFactor. Capture moves after these projection writes, not before them.

Native jobs0,1,2,3 owners0,1,0,1; quartet producer parity has jobs0,2,4,6
owners0,1,0,1. Startup current owner prepares first pending; peer sends original
no-op. In iterationj owner consumes pending(j), peer prepares pending(j+stride).
Each lane holds at most one pending, no new prepare on that lane until its
post-S2 projection finishes. Explicit pendingChunk/valid tracks this lifetime.
Final owner projects/captures last pending before task drain; no extra SyncAll.

Same M pipe S1 remains serial, same V lane projection/S2 remains serial.
A can cover two projection halves with S1; B can shorten solve publication
but delays factor completion. Full-factor still means six factors+metadata,
solve still only M/A. Existing peer score no-op/real-ready and CubeReady0 each
consumed once. Future FREE wait occurs only on nonowner preparing next; current
owner S2 does not depend on it. Cache/prefix leased until projection last read.
Four GM slots/last consumers/FREE and all consumer ready/state guarantees stay
as G3/G1.15 rotations/seq task reuse must be tested, not assumed from names.

|Native iteration|lane0|lane1|AIC|tail/ownership|
|---|---|---|---|---|
|startup0|prepare/cache0, publish score0|original peer no-op|S1(0)|cache0 lives until projection0 finishes|
|0|consume score0, S2(0); B then projection0|prepare/cache1|S1(1) after score1|current S2 does not wait future FREE|
|1|prepare/cache2|consume score1,S2(1); B then projection1|S1(2) after score2|lane1 pending1 retired before lane1 job3|
|2|consume score2,S2(2); B then projection2|prepare/cache3|S1(3) after score3|lane0 cache2 is not overwritten early|
|3/drain|peer terminal no-op|S2(3),B projection3,capture3|original counter drain|no pending survives the task|

A performs its two projections before its S2, after score publication; B's
entire projection stays after S2 and real solve publication. The table names
native global chunks. Quartet uses stride2 jobs per producer (0,2,4,6 or
1,3,5,7), with owner parity from chunk/2, and otherwise the same local job
state machine. Existing next-S0/S2 and next-S1/S2 overlap is preserved, not
claimed as new. Both projection and inverse use one V lane and remain serial.

No new event/counter is allocated by production G4. Cache Copy has PIPE_V
last-read completion before original Work norm overwrite. Score writes retain
original V_MTE3/MTE3_S and score-ready publication; CubeReady0 still represents
real S1 completion. S2 still retires M/A via MTE3_S before solve epoch. A's
full-factor follows projection; B's full-factor and capture move after pending
projection. Consumer ready0/1, D/Delta/state events, FREE and task-done keep
their original generations, including no-op paths. The trace-only completion
events/GM tail are separately budgeted and absent from Release production.

## Validation plan and limits

First A complete gate/measure, then B complete gate/measure; not inferred from A.
PureCopy component must compare uint8 including ±0/unique/extreme, poison Work
between cache write and projection to validate B lifetime. Full prepare fields,
outputs/state use uint8 views; historical torch.equal is numerical equality
only. Short1/2/3/5/9/16/21,zero/legal initial,quartet/varlen/wrap/no-prefetch;
fresh8 model checks and matching original mixed/FP64 receipts, original auxiliary
state strict failure separate. Actual A3 same-chip warm2/repeat5, baseline/A/B
brackets and C64 three-task sums; fixed G3 selection is part of every receipt.
Independent local completion observations/compiled copy mechanism, no cross
group clock subtraction. No claim of benefits before device evidence.
