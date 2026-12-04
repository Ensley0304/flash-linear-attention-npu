# H8 Prepare supply and bounded shared pool

Design rules V2. Experimental private entry only; public/C64/CP unchanged.
Baseline 85147d98 preserves the accepted BF16 bridges/EarlyGamma and exact
old/B fallbacks. Target H8 dense T16384/131072 only, BF16 q/k/v, K=V128.
Other six model cases retain the recorded selection; no double-head consumer.

## First: causal supply observation

Same DGL dtype/slot strategy in FULL and REPLAY_H, same eight consumer heads.
Independent second GM trace tail, 1024-byte records indexed by
`(sequence,head,physical-group,AIV-lane,sample)`; sample chunks 8/128/512/2048.
Producer's one pending prepared job stays in scalar storage until its owner
finishes S2. Only then, after M/A epoch publication, dump 128 bytes through
UB `[176,176.125)KiB`, above gate `[160,176)KiB` and S2 scratch.
No tensor or flag storage alias. Gate/norm observations add V_S completion
fences; S1 observations add MTE2_S/FIX_S. They perturb the schedule and report
local completion-observed upper bounds, never busy time or cross-core deltas.
Uninstrumented production objects remain immutable. Output and state must
equal the matching dtype production before interpreting any trace.

Producer fields: lease 6→7; gate 8→9; norm halves 10→11,16→17;
score factors 12→13,18→19; projection factors 14→15,20→21;
factor published22; score DMA23→24; S2 issue25; M/A DMA complete26;
solve published27. AIC uses standard fields1 factor wait issue,2 inputs
complete,3 S1 Fixpipe complete. Consumer AIV standard fields21 factor
acquired,22 metadata complete,23→24 solve acquire,25 VecReady1 issue;
existing fields retain bridge/state meanings. Differences are per same lane.

## Candidate: 12P + 8C

Let N=T/32,F=8N. Producer p handles f=p+12*n; head=f%8,chunk=f/8.
Consumer 12+h owns state of h and walks chunk in order. Exactly20 resident
MIX groups; group-local n determines alternating AIV owner, UB metadata bank
and local CrossCore ordinal. Global chunk determines record slot and epoch.
For P12, each producer alternates heads h/h+4. No state crosses consumers.

Retain four records/head, original 180KiB payload +1KiB metadata per record.
GM payload 8*4*181KiB=5.65625MiB. Reuse the proven Pc epoch addressing with
logical index `2*head+lane`, aivCount16: reserved prefix4KiB; FREE8KiB;
task-done gap0.5KiB; factor8KiB; solve8KiB, total28.5KiB. Every epoch has
128-byte stride. Factor is duplicated for both consumer lanes; solve writer
is local-job owner, acquired by consumer lane `((head+8*chunk)/P)&1`.
Each generation has one writer f%12; lease requires both previous lane FREE
epochs before writing any producer field. Metadata banks and scratch remain
180KiB/AIV; Cube L1/L0 slots and numerical boundaries unchanged.

P owner computes S2(n) while peer prepares n+1; AIC can issue S1(n+1) after
S1(n). Never make owner wait for future lease before current S2 publication.
Score-ready no-op tokens from the other lane must be issued before its
lookahead lease wait. All local flag tokens drain on finite tail. One launch
initialization barrier only after every epoch writer initialized its fields.
No per-job global collective. FREE dependency points strictly backward to
earlier logical chunks; all20 participants are resident, no oversubscription.

Last readers: producer factors after consumer input DMAs; M/A after delayed
output A read, preserved in independent L1 output bank. Consumer state/D/
Ccorr/Delta fields are not producer-written. Existing two-lane last-reader
release remains, with per-head addressing replacing physical peer indexing.
Do not shorten FREE merely to increase supply. Trace decides whether P is
the bottleneck; reducing job count to2/3 is only a conditional model.

Validation: CPU mapping/lease enumeration, short2/3/5/9 chunks and ring wrap,
zero/nonzero legal initial state, bytewise at identical dtype. H8 long dense
FULL/H trace first; untraced H8 short/long pool/old/pool warm2 repeat5 on same
A3 physical chip, then reverse confirmation. Positive cases proceed to full
eight mixed-tolerance output/finite-state and C64 three-task comparison.
Retain all raw CSV, loaded object/source hashes and PID ownership guards.
No score-first variable mixed with pool; it has a separate future checkpoint.

## Implementation and causal observations

`pool.h` is a private entry, `pool_consumer.inc` retains the exact85147d98
consumer operations with diagnostics removed, quartet=false and V128.
P8 control and P12 both use C physical groups12..19, Block20/Mix40. P8's
groups8..11 participate in initialization then exit. Also retain legacy
Block16 consumer mapping to expose any mapping/protocol cost independently.
Both P versions preserve alternating whole-job AIV ownership, current S2
while peer prepares next, and S1(next) independent of S2(current). The
consumer fixed state chain, factor prefetch, slots and DGL dtype are equal.

Producer0/P12 launch schedule (consumer states always separate):

|Local job|Logical task|Owner|Peer useful work|AIC|
|---|---|---|---|---|
|0|h0,c0|AIV0 gate/factors then S2|AIV1 prepares h4,c1|S1(0), then S1(1) without S2(0) wait|
|1|h4,c1|AIV1 S2|AIV0 prepares h0,c3|S1(1), then S1(2)|
|2|h0,c3|AIV0 S2|AIV1 leases/prepares h4,c4|S1(2), then S1(3)|
|tail|last valid f|one owner S2/MA|peer has no future prepare, still consumes score token|last S1/FIX completes; no new token|

Resource/lifetime table, KiB absolute offsets per participating core:

|Memory|Byte range or shape|Last consumer/reuse condition|
|---|---|---|
|P UB|[40,44) metadata2banks; [44,180) two68KiB work zones|local n bank's beta last S2 read; gate/norm/score scratch only local lane, no state|
|P L1|[0,48) three score factors,2banks each|S1 LoadData completes before same bank next write, score helper preserves MTE dependencies|
|P L0|same B allocation: A26KiB/B56KiB/C128KiB|S1 complete helper and FIX retirement before next score; no invented overlap within score|
|C UB|[0,32) BF16 state2banks; V[32,40); metadata[40,44); work[44,180)|unchanged DGL; scaled state work+[32,64), BF16 staging work+[68,84) nonalias|
|C L1|Q/Kplus/Kres[48,96)2banks each8KiB; M/A[96,104)2banks each2KiB; Ccorr[104,120),Y[120,136)2banks each8KiB; state[136,200)2banks each32KiB|unchanged last MMAD/input DMAs and output consumers; score[0,48)unused by C|
|C L0A|D[0,8),E[8,16),Kres[16,24),M/A[24,26)KiB|M→MTE1 per-slot last-read event before reload|
|C L0B|state[0,32),Ccorr[32,40),Y[40,48)/[48,56)KiB|state-free and Y FIX→MTE1 plus last output MMAD, exact B events|
|C L0C|E[0,16)/[16,32),D[32,48),Y[48,64),Delta[64,128)KiB|M→FIX result ready, FIX→M retirement, exact B; no Delta double buffer|
|GM/head|4*(180KiB record+1KiB metadata)|P writes factor[0,48),MA[48,52),score[60,68) and metadata; C alone writes Ccorr,D,Delta,state|
|GM epoch|28.5KiB after 8head payload|one writer per generation, both lane FREEs acquired before producer writes; 128B alignment|

H8 baseline uses same-chunk output (LagOutput=false); output-lag is retained
on unchanged H4 quartet routes only. No new output-lag behavior is claimed.
FREE(c) at consumer c+1 follows last M/A/factor/metadata DMA of c and the
state(c) load for next D/E. P does not overwrite state but this conservative
release is retained. New pool changes producer binding, unlike A5 whose
same-head work drains before task switch; only same-head C state semantics
and the two-lane independent-job pipeline are shared concepts.

Supply v2 trace SHA256
`746ea5ce876e88c1d55c8a7254aca2ea1549aa789faf78497c09cb28344cf2ca`.
H8T131072 dense DGL FULL matched production output/state bytewise. Median
local elapsed ticks: factor acquire118, Ccorr→solve acquire5.5,
D-wait-issue→Ccorr-complete26, Delta-arrived→state-complete32. Matched
H-only factor acquire1, solve0, D→Ccorr26, Delta→state31. Producer gate119,
norm halves63/63, score-factor halves45/45, projection39/39, score DMA8,
S2 issue89, subsequent MA retirement34, epoch publish5; FREE10.
AIC inputs-complete498.5 includes upstream factor waiting; S1 complete33.
These sampled, fence-perturbed intervals support trying increased supply,
not a sum/busy lower bound, nor a claim that118 ticks are all removable.
Producer samples are even chunks and therefore owner AIV0 on the legacy
P8 mapping. Consumer samples cover both AIV lanes. Do not present this as
independent producer AIV1 service-time measurement.
HO/H second producer tail is explicitly cleared and has no producer rows;
v1 stale producer rows in replay are excluded, not interpreted as work.

Finite actor model passes P8/P12 × 2/3/5/9/512/4096 chunks with bounded
four-slot leases and full tail. Device short/long validation remains the
authority for actual CANN ordering and numerical equivalence.
