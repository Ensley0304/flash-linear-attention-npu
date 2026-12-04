# V2 recurrence replay baseline

Historical design/checkpoints. Final recovered results, matched measurement
scope and current completion status are in
[the results report](replay-h-baseline-results-2026-12-04.md). Pending/blocked
statements below describe the earlier checkpoints, not the current state.

Base: exact `9afa2b23`, isolated branch `codex/kda-c32-replay-baseline-a3`.
This is a counterfactual diagnostic, not a full-forward performance candidate.
Public schema, host tiling, default/C64/CP routes are unchanged. Private direct
ACL entry instantiates the same P/C template and physical mapping.

## Modes and ownership

| Mode | Producer groups | Consumer groups | Output |
| --- | --- | --- | --- |
| FULL (0) | original online Prepare | original recurrence | original lag/drain |
| CAPTURE (1) | original Prepare plus byte capture | same as FULL | same as FULL |
| REPLAY_HO (2) | idle, participate in original grid initialization/drain only | real D/Ccorr/Y/Delta/state, immutable factors | original lag/drain |
| REPLAY_H (3) | same as HO | same state math; no E projection, A load or O accumulation | disabled |
| PREPARE (4) | original S0/S1/S2, captures consumer fields | idle | disabled |

CAPTURE verifies FULL output/state unchanged. PREPARE factor bytes must equal
CAPTURE, so its stand-alone production time is not assumed from FULL minus HO.
PREPARE includes capture DMA; it retains all resident groups and setup, removes
consumer FREE backpressure, and never claims final fused throughput. Sparse
intra-stage trace is pending; wall measurements are not Task Duration.

Immutable addresses are `(globalToken/32 * heads + head) * 29KiB` across all
sequences, with 24KiB Qplus/Kplus/Kres BF16 ND (each 32x128), 4KiB M/A BF16 ND
(each 32x32), 128B beta FP32 and 512B gamma FP32, followed by 384B padding.
Each slot writes 29312 bytes, reserves 29696 bytes. For T131072/H8 allocation
is 973078528 bytes; each real chunk has a unique record. No score factors,
mutable Ccorr/D/Delta/state or unneeded prefix matrix are captured.

Original four-slot mutable record rings remain separate. A shifted GlobalTensor
base preserves the original factor offsets: only Qplus/Kplus/Kres are read
through it; M/A and metadata have explicit compact addresses. Factor prefetch
uses the next global chunk address, never the mutable ring. Every invocation
seeds the original BF16 state from zero or the same FP32 initial state. Quartet
initial-state behavior is not extended beyond the original route.

The capture lane is the original solve owner, after M/A's MTE3 completion.
It uses dead WorkUb scratch in 4KiB tiles, with MTE2→MTE3 then MTE3→MTE2
completion before reuse; metadata copies only its 640 valid bytes. CAPTURE
publishes original solve-ready after all capture stores retire. Replay removes
factor/solve epoch waits and producer task-done rendezvous. Both consumer AIVs
still issue local VecReady0/1 after metadata/Ccorr DMA; AIC still issues D/Delta
and waits for real StateReady. Idle producer groups remain in grid barriers,
so mapping/block counts are held constant. FREE stores are omitted in replay.

E/A/Y have unchanged two-bank lifetimes in HO: O(j-1) finishes before its Y bank
is reused, last O drains at the last chunk. H suppresses only output consumers;
no D/Ccorr/Y/Delta/state is precomputed. Sequence seed and ring state reset are
unchanged, with monotonically advanced local flag generations in balanced varlen.

## Reproduction and current gates

Server: `root@199.211.3.2`, verified hostname `localhost.localdomain`, user root,
directory /root; private root `/data/codex-kda-c32-replay-20261204`. CANN P009,
physical chip13=NPU6/Chip1 (initial matrix), chip15=NPU7/Chip1 (Prepare canary).
Only healthy chips with no listed user process were selected. No shared OPP or
venv is modified; direct binary and ACL shim are private. Build source and object
hashes must accompany final results. Build uses Release `-O2`, five independent
compiler processes. `tests/compile/build_c32_replay.sh` records SHA256.

Initial four-mode build: all H1/H4 × 2/3/5/9 chunk cases with nonzero initial
state passed output/state bytewise checks, then all eight target cases passed
HO output and H/HO final-state bytewise comparisons. These are not FP64 gates
or profiler results. Initial full wall H4T16 dense about 2.13ms, HO 2.03ms,
H 1.95ms; do not use wall differences as instruction time. The later five-mode
Prepare canary H4/9chunks also passed exact factor comparison.

Named five-mode build and complete FP64/msprof matrix remain in progress.
Existing FP64 scripts print NRMSE/maxabs/nonfinite but define no formal numeric
threshold; preserve this distinction. No 1.8x claim is made.

## Interrupted collection checkpoint

After the complete initial four-mode bytewise matrix, the named five-mode
build passed its H4/9chunk initial-state canary including standalone Prepare
factor equality. Five paired sessions were observed completed on physical
chip15, NPU7/Chip1, before SSH/SCP to the server began timing out. A chip13
profiling attempt was rejected **before** sampling when four external python3
PIDs appeared; no chip13 performance data from that attempt is accepted.

The following numbers are console-observed raw-CSV recomputation, not yet a
downloaded final evidence package. All are median Task Duration microseconds,
2 warmups/5 samples, FULL/HO/H/Prepare/FULL pairing. C64 full is the per-call
sum of its three tasks; C64 H is the real isolated task in that same call.

| Case | FULL | HO | H | Prepare including capture | C64 full | C64 H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H4 T16K dense | 2179.637 | 2078.539 | 2012.380 | 1727.426 | 2424.851 | 1892.062 |
| H4 T128K dense | 17304.294 | 16506.870 | 16021.760 | 14003.160 | 19768.206 | 15524.730 |
| H4 T16K varlen | 1878.823 | 1809.484 | 1646.387 | 2134.758 | 2084.018 | 1535.389 |
| H4 T128K varlen | 14901.742 | 14760.045 | 13479.491 | 17374.693 | 16826.644 | 12568.889 |
| H8 T16K dense | 3018.420 | 2949.861 | 2678.886 | 3495.710 | 3063.718 | 1959.201 |

Important statistics correction: the first online summary's substring match
`_h` also selected `_ho`. Those H values are invalid. The table above comes
from exact-name `summarize_chunk_kda_c32_replay.py` and correct raw rows.
The first quartet FP64 state metric (NRMSE 1.41996) is also invalid: the host
snapshot viewed `[2,128,64]` V shards as a contiguous `[128,128]` state. The
host now permutes/concatenates V shards; two quartet state FP64 diagnostics
must be rerun. Raw state bytewise comparisons were valid and unaffected.
H4T16 dense output FP64 diagnostic: NRMSE 0.0041358993881, maxabs
0.0000319016562, nonfinite 0. No formal threshold is inferred from these values.

For H4 long dense, FULL−HO=797.424us and HO−H=485.110us; H alone is still
16021.760us against `19768.206/1.8=10982.337us`. These are schedule/competition
increments, not pure instruction times. Removing online Prepare and output
therefore does not close the current recurrence/bridge gap. This does not
authorize a second structural optimization in this step.

Remote records: `/data/codex-kda-c32-replay-20261204/named-v3/profiles-chip15/`,
including per-case JSON/log, op_summary CSV, occupancy before/after and
`corrected-task-summary.json`; build hashes in `named-v3/replay-build/sha256.txt`.
The initial complete bytewise matrix is in the parent directory's small and
dense/varlen JSON files. The source archives `source-v2.tar` and `source-v3.tar`
pin the compiled revisions independently of later diagnostic edits.

Still required after connection recovery: download/verify source/object hashes
and raw CSVs, inspect the last three sessions (do not presume completion),
rerun corrected quartet state FP64, final named-build small matrix, verify
counts/occupancy for every accepted session, and collect output-verified sparse
local-clock stage traces. A sparse-trace source draft was saved locally outside
the repository (`outputs/c32-replay-sparse-pending.h`); it is not compiled or
accepted and is excluded from the retained kernel. No trace timing is claimed.

## Recovery attempt, December 4, 10:13–10:16 Asia/Shanghai

Three bounded public-key SSH attempts (`BatchMode=yes`, `ConnectTimeout=10`)
to the same authorized A3 `root@199.211.3.2` failed at TCP port22 with
`Connection timed out`. No authenticated command ran, so current identity,
device occupancy, remote task status and last three records remain unknown.
No remote build/test was launched in this recovery attempt. No performance or
precision result is added and step one remains incomplete.

Prepared `tests/compile/collect_c32_replay_evidence.sh` for the next successful
connection. It only records identity/process/occupancy, checks current private
objects against the build-time hashes, and packages existing JSON/log/CSV,
objects/shim and source-v3.tar. It performs no rebuild or NPU execution. Download
`recovery-evidence.tar` plus its SHA256 first; a hash-check failure is preserved
in the package and must invalidate affected binaries rather than being ignored.
Only then decide which rows need supplementation. The collector has not run.

Local preserved archive `outputs/c32-replay-source.tar` SHA256 is
`44FE7988C4CD766C829A4E03510370339E9AD31F298DC87F4E564EEDC02E0BC2`;
the pending trace header SHA256 is
`9DF532BBB2DE2FF3992C30D622B6DF11FC39B056A341EA647B64EAE853CB423E`.
These are local hashes; remote source-v3/object equality is still unverified.
The exact-name summary now also requires FULL/HO/H/Prepare to share the same
Device_id, Block Num and Mix Block Num. Python syntax and git whitespace checks
passed locally; no new raw data was available to execute that added check.

Resume order: collect/verify existing files → audit all eight paired rows and
nonfinite/FP64 records → rerun only missing/invalid records and corrected quartet
state diagnostics → compile/test sparse trace → explain the slowest consumer.
No second-step state migration or other optimization was started.
