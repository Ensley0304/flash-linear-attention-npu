# Persistent generic R1 development validation (temporary)

Base combined17618d13 full20/byte/original-mixed/performance proven externally.
Current D0 counts/metadata/raw-tail diagnostic: unbuilt WIP, not accepted.
No NPU job; .166 phy0 last HealthOK/ErrorNA/No process.

Design: docs/design.md and external PERSISTENT_GENERAL_R1_IMPLEMENTATION.md.
CPU model194 mapping cases/1,833,684jobs and1320 randomized actor traces/
4,183,808steps supports scheduler only, not24 hardware or numerical precision.
D0 packed input bytes before D1 full pipeline; D2 original mixed+same-actor wrap
and reset; D3 full20 paired raw/load proof. A probe is never FULL correctness.

Old1..16 numerical implementations stay available. This development-only file
must be removed after evidence is finalized and before production integration.


D0v1 81fa4ee6 built fd18e0ab940b, canonical MD5 lib+packed kernel PASS using
explicit extracted experimental-vendor paths. First probe failed header check:
only first32B of128B updated, remainder poison. No runtime fault/timeout;
card0 HealthOK/ErrorNA/No process afterward. Actual CANN9.2 kernel_scalar.h
WriteGmBypassDCacheImpl documents writes only offsets[0,32) per128B range.
The diagnostic header/journal incorrectly used contiguous bypass stores.
Counts at separate128B addresses and inherited ring flags already obey this.
D0v2 changes only header/journal to four uint64 words per128B line; numerical
implementation still absent. Rebuild/retest required, no D0 pass claimed.


D0v2 0515ffba/9eecb2e85542 passed35 guarded requests,1316 actual jobs,
1028 raw tails,32 canonical BF16 seed tables,12 requests with one logical AIV
processing multiple true sequences. Separate CPU process re-read all35 actual
PT containers, inverse-encoded metadata, packed original bytes, before/after
inputs, KV/VK seed conversion and workspace canaries: PASS, noNPU module.
This closes metadata/raw-load scope only; no FULL numerical/performance claim.

Next D1 tests reused Prepare+score+Solve before recurrent consumers. State cores
will act only as diagnostic credit drainers after factor/M/A ready; no state
math or attention output is claimed. This allows true slot wrap and long-span
H4 short/long arithmetic branches before new consumers are introduced. Capture
last8 real jobs per owner. Original unchanged native numerical bodies provide
per-sequence component references, with a diagnostic header written after their
normal execution. Reference slicing/launch loops are test-only, never candidate
production or performance. Compare six BF16 P fields, full M/A and BV, valid
three FP32 score tiles, metadata beta/gamma, packed Gamma and mapped epochs.

D1 source implemented: unchanged Prepare/score/Solve arithmetic copied from17618, compact owner mapping and per-span H4 ScoreOrder, raw partial one-head view, sparse pre-publication journal, two-band diagnostic FREE drainers. Native bodies append test-only workspace header; outputs are diagnostic, not attention evidence. Package build and component actual byte comparison pending.

D1 preflight identified a diagnostic-only output overlap: native Run can finish tail MTE3 after its last internal gang join, so workspace header into o must have its own post-Run gang join. Add only to native reference capture, never to candidate flow or measured production. v1 not run on NPU; corrected source requires rebuild.

D1v1 build failed before NPU: CCE diagnosed non-pointer flags declared through a comma-separated GM_ADDR macro. Split the two declarations. Follow-on missing MIX objects are derivative link errors, not an independent runtime issue. Complete original compiler log retained.

D1 cf51b4b66 / wheel d7143c561861 passed52 component calls/2336 jobs. Independent CPU process reopened141 actual PT containers, checked sparse headers, storage offsets/alias, inverse metadata, true input reference slice binding, P/M/A/BV/Gamma/lower-score bytes and finite/canaries. No NPU module imported; card healthy/released. Small4 calls72jobs additionally reviewed8 PT. Import-order harness failure before kernel and CPU-reader variable-name failure retained; no kernel/output mismatch. FULL numerical state/reset/exports remain pending.

D2 implemented actual V64 consumer from unchanged accepted body, real seq seed reset with continuous owner parity/epochs, valid-row public output, BF16 final canonical snapshots and single post-join FP32 KV/VK endpoint. Native diagnostic headers/join removed. Temporary journal/actual user-pointer marker only in new17/18 unused D/counts512 regions, no extra synchronization; trace build not performance. Compile and FULL actual precision pending.

D2 trace b91184e24ccc/3af380b45 passed12 smoke FULL calls, independent24 actual PT containers:12whole/72head/288seq-boundary windows/8exported states, two actual workspace captures inverse-mapped. Expanded248 actual FULL calls also passed against immutable17618, includingS00/S01KV/VK/S10/nonzeroS11KV/VK/explicitzero seed, two poisons, arbitrary Ns2/3/4/16, slot wrap, weak gates, long spans and odd-parity seq reset. Attention/state literal SHA equality is required, not only torch.equal (+/-0). Expanded independent actual reread ongoing. D1 separate mmap score byte review also confirmed all2336 lower-score arrays including signed zeros; no whole-matrix resampling. Next build changes only compile-time diagnostic flag false; no extra optimization. Off data equivalence and current20/complete performance pending.
