# Fixed-resource V128 output lag and P12 diagnostic side branch

Updated priority: fixed original H8 P8+C8 (16 MIX), not P12 mapping, is the
main before/after experiment. `chunk_kda_c32_fixed8_lag.cpp` instantiates the
original `RunProducerConsumer` with only LagOutput changed. The runtime entry
strictly rejects anything outside H8/dense/taskCount8/blockNum16. H4 and all
varlen routes remain exact frozen fallbacks. P12 scheduled diagnostic below is
a separate, 20-MIX side experiment; its gain cannot be attributed to alignment.

The 1/2/3/5/9 chunk tests cover zero/random nonzero initial state, poisoned
output/final/ring, all128 value columns, both banks, slot wrap and tail.
Scheduled factors/M/A/beta/gamma suffixes also match original captured bytes.
FULL/HO output and state and H state must match the same-dtype DGL reference.
Formal mixed output rule remains unchanged; auxiliary exported FP32 state is
reported separately, including the known failure of the original strict rule.

Native trace is a separate build (`KDA_REPLAY_SPARSE_TRACE`,
`KDA_SLOT_SPARSE_TRACE`, `KDA_FIXED_LAG_TRACE`), consecutive chunks8..11.
Each(seq,head,group,lane,sample) has its own1024-byte record, in two independent
GM tails after the full-T readonly factors. Lag trace observes D completion
only after E and O(c-1) have issued; it does not insert a scalar D wait before
that work. Slot completion observations are upper bounds with fence/scalar
perturbation, never busy times; ordinary Replay AIC helper marks are issue or
mixed regions, not comparable old/B completion intervals. AIV Ccorr MTE3 and
state MTE3 fences keep their actual-completion meaning. No cross-core
timestamp subtraction. Formal timing uses trace-off objects only.

Design rules V2; parent9e982f0d. Only H8 dense16K/128K, same DGL boundaries,
20 resident MIX, consumer12..19. Six other private routes exact fallback.
Original pool.h/consumer.inc and raw14-argument objects remain immutable;
scheduled helpers/entries separate, baseline trace-off recompile must match.

First measure matched FULL/HO/H: replay uses trusted original V2 full-T
Qplus/Kplus/Kres BF16 matrices, BF16 M/A and FP32 beta/gamma; no recurrent
intermediate precomputed. P groups participate in launch initialization then
exit in replay, local consumer D/Ccorr/Y/Delta/state handshakes remain. All
launches reset state, full output and final state checked against DGL. HO/H
are counterfactual diagnostics, not deliverable performance; mapping identical.

Trace is explicitly allocated after immutable stream, independent of payload
and epochs.20groups*3lanes*8samples*1024bytes=491520bytes. Producer samples
local n8/23/128/143/512/527/last2, with ordinal parity and actual(head,chunk)
stored. Consumers sample same global chunk ordinals plus tail; addresses keyed
by(group,lane,sample) and record carries n/head/chunk, never aliases. Producer
AIV retains one pending job record until its S2 publication, dumps after epoch;
consumer dumps after state observation. Dump outside marked frame. Sparse
completion fences explicitly perturb elapsed; no cross-core subtraction/busy
or additive lower bound. P timing includes lease/gate/norm/score/projection,
true score publication, S1 input/M/FIX and S2/M-A completion. C distinguishes
factor/Ccorr/solve/VecReady1, Y/Delta/state completion and output placement.

Candidate only after evidence supports consumer/output gate: V128 output lag.
At c: D/E(c), O(c-1), Ccorr/M-A rendezvous, Y(c), Delta(c) and Delta-ready,
state update; final c additionally O(c). No new formula, dtype or StateReady
timing. Crucially previous O uses128 columns, not inherited dead64 branch.

Last consumers (same allocations as B): E L0C[0,16)/[16,32)KiB retained until
O(c)'s FIX_M retirement before E(c+2). L1 A[100,104)KiB two2KiB banks, Y
[120,136)KiB two8KiB banks. L0B Y[40,48)/[48,56)KiB; O(c) consumes before
Y(c+2) reload, because intervening Y/Delta M chain retires prior O MMAD.
L0A A/M[24,26)KiB has existing M_MTE1 last-read waits; E[8,16),D[0,8),Kres
[16,24) distinct. L0C Delta[64,128) single buffer unchanged. No extra storage.
FREE still c-1 released at c Ccorr/M-A rendezvous: all old GM factors/M/A read
in prior iteration; delayed O only reads retained L1/L0 fields. State old value
read by D/E before update; next D still needs actual complete state.

Startup c0 retains E0/A0/Y0, no O(-1). Steady c1 emits O0 after D/E1 and before
Y1; bank0 not reused by Y2/E2 until last read/FIX retirement. Tail emits O(N-2)
then O(N-1), consumes exactly one Delta-ready/state-ready pair per chunk,
EndTask drains all outputs.2/3/5/9 and wrap+poison/initial checks mandatory.

Select one variable, no score-first mixed with lag. If producer remains main
limit, evaluate score-first independently with true S1 input+M/FIX completion,
preserve FP32 norm0 scratch and exact factors. No early-flag-only experiment.
Positive H8 FULL A/B/A warm2 repeat5 must reverse confirm before selected-eight
complete C64 comparison; optional final state off both timing sides. No ATK
runner, original mixed output gate; original auxiliary FP32 state failure stays
explicit. Archive source/object/shim/raw/PID guards, no full simulator claim.
