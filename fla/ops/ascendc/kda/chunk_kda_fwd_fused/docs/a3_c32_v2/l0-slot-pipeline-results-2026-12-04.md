# B results: independent L0 slots on A3

B is retained as a private, reversible A+B candidate; three H4 cases are the confirmed private development baseline, with original fallback for the other five cases. Three long H-only cases are faster than A-only by 0.55–0.70% in median. Full-forward gains are small and case-dependent; the eight C64/B ratios are 1.0135–1.1757×, so the 1.8× goal remains open. No public/default/C64/CP route changed.

## Completion and limits

| Layer | Result |
| --- | --- |
| Design | Complete dependency, bank, event and startup/steady/drain contract in [design](l0-slot-pipeline-design-2026-12-04.md). |
| Implementation | Independent A26KiB/B56KiB inputs, unchanged C128KiB, staged load/MMAD/FIX/retire, per-task drain; single head, same mapping, no new launch. |
| Correctness | Component 16 pattern/layout cases, 12 short recurrence cases, nonzero initial-state V128, quartet zero-state, eight full output/state bytewise, FP64 nonfinite=0. |
| Overlap evidence | Completed component instruction simulator proves MTE1/M/FIX overlap. Real integrated H4-long and H8-long-varlen sparse trace verifies generation/event receipts and issue/completion observations with unchanged output/state. Full recurrence simulator failed; no complete full-H instruction timeline is claimed. |
| Core gain | Three H-only long cases: B/A 0.99298–0.99448. Small gain, retained rather than extrapolated. |
| Fusion gain | Eight cases measured, not uniformly significant. Keep candidate and original/A-only fallbacks; do not claim every case improves. |

## Versions, hardware and measurement scope

- Source base: 268fde00 (A-only), math/output-lag 9afa2b23, replay framework 5e7546ad. Current branch `codex/kda-c32-l0-slot-pipeline-a3`; see the introducing commit for exact final source. No second head, W/U, state-format or algebra change.
- Device: `root@199.211.3.2`, Ascend910_9362, CANN9.3.0.P009, physical15=NPU7 Chip1. Identity and mapping verified; every formal row has pre/during/post occupancy and PID ancestry audit, all valid.
- Private root `/data/codex-kda-c32-slots-b-20261204`. Release `-O2 --cce-aicore-arch=dav-c220 --cce-aicore-only`; all compared raw launches use the same explicit hardware-sync-base **14-argument** ABI. Old13 artifacts are not used.
- Seed20261201; B1, K=V128. Dense H4 uses existing V64 quartet (16 groups), H8 dense16 groups; varlen H4/H8 uses original16/20 groups. Single-head ownership; task switches drain first. Replay H retains idle producer groups and full-T unique factor stream, not a short repeated ring.
- All formal times below are **msprof Task Duration**, warm2/repeat5, no trace, attention-only (`output_final_state=false`) on both C32 and C64. Correctness separately exports state. Original/A/B/original are in the same session, same chip/input. Wall values are separate in per-case JSON.
- C32 is one MIX task/launch; C64 full is Prepare+H+Finalize, three consecutive tasks per call summed before median/min/max. Offline verifier checks the entire measured task sequence: harness zero/copy/equality kernels are before timing and no extra adaptation task is hidden.
- Direct CPU FP64 metrics are diagnostics: the inherited script defines no formal numeric threshold. Bytewise equality to the trusted original propagates these metrics to A/B; no tolerance was relaxed. No ATK runner was executed.

## H-only core A/B/A

All values µs, median. Full five samples and min/max: `core-b-v1/summary.json`.

| Case | Original | A-only | B=A+B | Original again | B/A | B/original |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| h8-t131072-dense | 20643.608 | 20214.176 | 20102.558 | 20656.387 | 0.994478 | 0.973791 |
| h4-t131072-dense | 15577.148 | 15453.951 | 15345.433 | 15580.049 | 0.992978 | 0.985125 |
| h8-t131072-varlen | 18313.434 | 17946.302 | 17845.484 | 18308.155 | 0.994382 | 0.974448 |

H8 long varlen A sample range17936.722–17947.641 vs B17832.184–17852.883µs is separated. H4/H8 dense medians improve too, but sampled ranges overlap more; do not describe the small effect as a large structural speedup.

## Complete fused eight-case table

Varlen is exactly `[0,T/8,3T/8,T]`; total T and heads are unchanged. Full/HO output and H/HO/full final state are bytewise equal to original on every row.

| Case | Original | A-only | B | Original again | C64 full | C64/B | B/C64 | B/A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| h4-t16384-dense | 2135.257 | 2118.138 | 2111.258 | 2135.538 | 2421.091 | 1.1468 | 0.872028 | 0.996752 |
| h4-t16384-varlen | 1838.563 | 1812.943 | 1808.163 | 1842.803 | 2060.379 | 1.1395 | 0.877588 | 0.997363 |
| h4-t131072-dense | 16998.660 | 16903.203 | 16836.823 | 16998.960 | 19795.164 | 1.1757 | 0.850552 | 0.996073 |
| h4-t131072-varlen | 14904.243 | 14915.802 | 14899.342 | 14893.842 | 16790.084 | 1.1269 | 0.887389 | 0.998896 |
| h8-t16384-dense | 2967.240 | 2967.501 | 2959.681 | 2973.200 | 3065.178 | 1.0356 | 0.965582 | 0.997365 |
| h8-t16384-varlen | 2604.108 | 2602.208 | 2603.248 | 2602.448 | 2827.944 | 1.0863 | 0.920544 | 1.000400 |
| h8-t131072-dense | 23852.703 | 23879.642 | 23855.664 | 23860.944 | 24178.076 | 1.0135 | 0.986665 | 0.998996 |
| h8-t131072-varlen | 21267.375 | 20924.782 | 20865.463 | 21274.295 | 22288.855 | 1.0682 | 0.936139 | 0.997165 |

| Case | A-only min…max | B min…max |
| --- | ---: | ---: |
| h4-t16384-dense | 2103.898…2121.758 | 2095.478…2112.418 |
| h4-t16384-varlen | 1805.844…1819.823 | 1799.904…1810.324 |
| h4-t131072-dense | 16859.543…16959.241 | 16828.924…16855.923 |
| h4-t131072-varlen | 14872.203…14957.561 | 14851.323…14930.342 |
| h8-t16384-dense | 2959.841…2980.620 | 2952.921…2974.921 |
| h8-t16384-varlen | 2600.028…2603.108 | 2600.508…2604.428 |
| h8-t131072-dense | 23834.024…23899.582 | 23819.064…23888.543 |
| h8-t131072-varlen | 20919.902…20927.242 | 20857.223…20868.323 |

B/A is clearest on long H4 dense and long H8 varlen (sample ranges separated). Short H4 dense/varlen median gains are retained as observations, with overlapping ranges. H4 long varlen and H8 dense are close to noise versus original; H8 short varlen is 0.04% slower than A-only. No per-case public promotion is made from those noisy results. The reverse-order confirmation below supersedes promotion decisions; small gains are accepted when reproduced, without a large-ROI requirement.

## Reverse-order full-call confirmation and selected baseline

One additional tight B/original/B session, same chip, same inputs/objects, no trace, warm2/repeat5 and final-state export off. All four ownership guards and bytewise checks passed; no FP64 recalculation or C64 timing was needed. Never combine this session’s old time with the first session’s C64 time.

| Case | B median | Original median | B again median | B/old | B again/old | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| h4-t16384-dense | 2117.938 | 2149.557 | 2119.318 | 0.985290 | 0.985932 | retain B |
| h4-t131072-dense | 16847.023 | 16984.521 | 16839.284 | 0.991905 | 0.991449 | retain B |
| h4-t16384-varlen | 1802.344 | 1850.443 | 1805.704 | 0.974007 | 0.975823 | retain B |
| h8-t131072-varlen | 20901.103 | 20869.323 | 20898.342 | 1.001523 | 1.001391 | original; not reproduced |

The H8 long-varlen initial1.89% result is not robust to this reversed ordering: B becomes0.14–0.15% slower, primarily because the original time falls while B is comparatively stable. The cause is not established. Do not turn that initial row into a confirmed gain or hard-code a B promotion. Retain both valid batches and the fallback.

| Fixed case | Private next baseline |
| --- | --- |
| h4-t16384-dense | A+B slots |
| h4-t16384-varlen | A+B slots |
| h4-t131072-dense | A+B slots |
| h4-t131072-varlen | original exact fallback (B unconfirmed) |
| h8-t16384-dense | original exact fallback (B unconfirmed) |
| h8-t16384-varlen | original exact fallback (B unconfirmed) |
| h8-t131072-dense | original exact fallback (B unconfirmed) |
| h8-t131072-varlen | original exact fallback (B unconfirmed) |

This is an explicit private artifact-selection manifest, not a newly timed public in-kernel router. `l0-slot-baseline-selection-2026-12-04.json` records exact full-object hashes. Future experiments use B for the three retained H4 cases and preserve original paths for the other five. No all-case promotion or 1.8× claim.

## Direct FP64 diagnostics

No nonfinite values in output or final state. The matrix below reports NRMSE/maxabs without inventing an acceptance threshold.

| Case | Output NRMSE | Output maxabs | State NRMSE | State maxabs |
| --- | ---: | ---: | ---: | ---: |
| h4-t16384-dense | 0.00413590 | 3.1901656e-05 | 0.00343442 | 0.00031736951 |
| h4-t16384-varlen | 0.00413550 | 3.1901656e-05 | 0.00340300 | 0.00035440744 |
| h4-t131072-dense | 0.00422833 | 3.5837611e-05 | 0.00355985 | 0.00040128912 |
| h4-t131072-varlen | 0.00422819 | 3.5837611e-05 | 0.00355220 | 0.00047621298 |
| h8-t16384-dense | 0.00420898 | 3.3166975e-05 | 0.00357075 | 0.00060380539 |
| h8-t16384-varlen | 0.00420849 | 3.3096627e-05 | 0.00354635 | 0.00060380539 |
| h8-t131072-dense | 0.00414041 | 5.4047849e-05 | 0.00341113 | 0.00036330907 |
| h8-t131072-varlen | 0.00414038 | 5.4047849e-05 | 0.00342138 | 0.00044272787 |

## Actual issue/retirement evidence

Completed P009 simulator component: `sim-component-v1-parsed.tar.gz`, extracted `simulator/visualize_data.bin`, `trace.json`, per-core instruction/code CSV, two AIV lanes (no-op in this component). Three real matrix/slot iterations use the same `ConsumerL0Slots` code and D/E/Y/Delta/O sizes; they do not include S4/S7/state recurrence or inter-group producer traffic. The hardware probe separately passes zero, cross16 basis, unique BF16 encoding and random patterns, N64/N128, both Y store layouts, nine generations.

Address-qualified dynamic trace has 15 MMAD,63 LOAD_2D,33 FIX instructions. `tests/analyze_chunk_kda_c32_slots_sim.py` checks all three iterations:

| Actual component window | Model overlap per iteration | Independent address |
| --- | ---: | --- |
| D MMAD / Kres MTE1 | 0.015676µs | L0A0x4000 vs D0x0000 |
| D MMAD / E MTE1 | 0.024324 and0.033513µs | E L0A0x2000/0x3000 |
| E MMAD / D Fixpipe | 0.067567µs | state read-only, D L0C0x8000 |
| Delta MMAD / O MTE1 | 0.000541 and0.002703µs | Small A0x6000/0x6400 vs Kres0x4000 |
| O MMAD / Delta Fixpipe | 0.015135µs | E C0x0000/0x4000 vs Delta C0x10000 |

Y Fixpipe is deliberately excluded from later L1 reads: last store end5.414594710µs, next load5.415675640µs in iteration0; all iterations checked. This preserves the old directed-Y failure constraint, rather than assuming disjoint addresses make it safe. These are simulator instruction intervals, not hardware busy or whole-kernel speedup; do not add overlapping pairs.

Full-H simulator attempt (`sim-real-h9-v1.log`) aborted in the model with `std::out_of_range` index4294967295/size3, signal6, before usable instruction dumps. msprof wrapper returned0 despite the application failure. This is **not** a full-H timeline and the root cause is unconfirmed. Component bin must not be relabeled as the full steady-state recurrence.

Real integrated sparse trace: corrected `trace-b-v2/h4-long.*` and `h8-long.*` (earlier `trace-b-v1` retained), H4 long dense quartet and H8 long varlen, plus short9-chunk quartet. Standard schemaV2 and independent second64-word frames are indexed `(seq,head,physical-group,lane,chunk)`, sample chunk8/128/512/2048. For each B mode:32 and72 actual consumer frames respectively, no alias/overwrite; M_MTE1 allocations are exactly3/4/5/6/7, other event pools checked. Actual event-fenced completion **observations** are upper bounds, not exact completion timestamps. Kres/nextKplus issue, output bank/generation and task drain can be reviewed in raw bins and decoders. No cross-core timestamp subtraction.

Version2 moves the D M_S completion observation from PreloadKres to TraceObserveD **after E issue**, consuming the same single token. H-only observes after Kres issue. Thus sampling no longer inserts a scalar D wait before E input issuance. Version2 also moves standard mark13 before the64-word GM dump. Production no-trace objects remain byte-identical. Version1 cannot prove D-M/E-input overlap because its early scalar wait suppresses that sampled window.

Fences perturb sampled scheduling. The following wall values describe the earlier version1 only; version2 values are in the raw JSON and the table below. Trace B full wall vs nontrace formal wall: H4 long17775.31 vs16919.13µs (+5.06%); H8 long varlen21089.36 vs20959.81µs (+0.62%). B H-only wall16237.45 vs16020.69µs (+1.35%) and19392.47 vs18945.84µs (+2.36%). These are different diagnostic runs and wall scope, not precise profiler overhead estimates. Formal Task Duration table is exclusively no-trace.

Important decoder limits: field35→31 is only the post-StateReady MTE2_S completion fence, not total state wait. Version1 standard mark12→13 also includes Delta/O completion fences and the64-word trace dump, so its ~500tick interval is not a production bottleneck or remaining state cost. Version2 excludes the dump, but still includes completion observations; neither is a pure state wait. B ordinary AIC markers are renamed issue/mixed intervals: old helper-complete durations must not be compared directly to these B issue durations. Use the slot-specific event-fenced fields for completion observations. AIV D→Ccorr and Delta→state MTE3_S retain their completion meaning, subject to sparse sampling disturbance. Sparse trace verifies protocol order and complete data, while the component instruction track demonstrates unfenced overlap. It does not prove the same overlap magnitude in the full recurrence.

Version2 diagnostic wall (single instrumented sample vs the first formal session wall median; not matched Task Duration):

| Case/mode | No-trace wall µs | Version2 trace wall µs | Difference |
| --- | ---: | ---: | ---: |
| h4-long slot_full | 16919.13 | 17498.02 | +3.42% |
| h4-long slot_h | 16020.69 | 16571.80 | +3.44% |
| h8-long slot_full | 20959.81 | 21033.00 | +0.35% |
| h8-long slot_h | 18945.84 | 18987.32 | +0.22% |

Version2 output and final state are again bytewise original for FULL/HO/H, short9-chunk quartet and both long representatives. Trace64-word record counts/event receipts are unchanged. Ordinary B AIC mixed ranges are not compared numerically with old helper-complete durations.

## Compiled provenance and exact fallback

`slots-build` measured objects:
```text
full 047c456990825fc77733a6db7872bb0e9943fce77742696897c05e7df8fb16b8
ho   f15031bd4f57c9b3c964923aa3e3a1da264dbd2f93e9713b2be69f0d570c996c
h    6e73d5d69c94797523f3a7766ec2c9fd3c6e64f1bf5e2140e6cc8ec5cf5f319a
```
`source-release-v1.tar` SHA256 `1f39a16021ba8eb5e3f806d9be64d54855b96eb5f68c388b516df4f181998dbc` is the exact source frozen before later trace-only edits. Initial `source-v1.tar` had the `AscendC::GetTPipePtr` namespace build failure and is **not** the compiled source. Final observation-v2 source rebuild into `slots-rebuild-v2` (also prior `slots-final-rebuild`) is byte-identical for full/ho/h; fallback-final-rebuild is byte-identical to original full/capture/ho/h/prepare. C64 installed package/OPP libraries/search order rechecked against phaseA manifest, all identical. Actual private objects, original/A references, disassembly and manifests are in the evidence archive.

Entire-object static disassembly sites (includes instantiated branches, not dynamic execution count):

| Object | LOAD incl transpose | MMAD | FIX | SetFlag | WaitFlag |
| --- | ---: | ---: | ---: | ---: | ---: |
| old-h | 432 | 18 | 10 | 133 | 265 |
| a-h | 102 | 18 | 6 | 133 | 265 |
| b-h | 105 | 18 | 7 | 193 | 334 |
| old-full | 768 | 35 | 22 | 433 | 563 |
| a-full | 324 | 35 | 19 | 433 | 565 |
| b-full | 323 | 34 | 21 | 489 | 633 |

H-only MMAD static sites remain18; source dimensions/recurrence/MMAD count are unchanged. Full static35→34 is not a removed mathematical multiplication: component dynamic sequence remains D/E/Y/Delta/O (five per chunk), and lag output drain is bytewise validated. Compiler branch/inlining differences cannot be translated into per-call work reductions. B adds explicit credit/event sites; their cost helps explain why the real gains are small even when overlap exists.

## Reproduction and evidence

All commands run from the private root after `source /usr/local/Ascend/cann-9.3.0.P009/set_env.sh`; `PY=/data/codex-kda-c32-output-lag-20261203/venv-output-lag/bin/python`, `ASCEND_RT_VISIBLE_DEVICES=15`, `OMP_NUM_THREADS=1`.

```bash
# Exact fallback/A-only objects are preserved under phaseA and reference-objects.
SLOTS_MODES="full:0 ho:2 h:3" bash tests/compile/build_c32_slots.sh
$PY tests/check_chunk_kda_c32_slots_probe.py --directory slots-build \
  --shim ../codex-kda-c32-bulk-l0-20261204/replay-sync-build/libreplay_acl.so \
  --steps 9 --output probe-9-current.json
$PY tests/profile_chunk_kda_c32_bulk.py --old ../codex-kda-c32-bulk-l0-20261204/replay-sync-build \
  --bulk ../codex-kda-c32-bulk-l0-20261204/bulk-build --slots slots-build \
  --output core-b-v1 --card 7 --chip 1 --sync-base
# FULL: add --full --reference-dir /data/codex-kda-c32-output-lag-20261203/repo/tests/atk/chunk_kda_fwd
# use a new --output directory; existing raw evidence must remain immutable.
REPLAY_BUILD_DIR=slots-trace REPLAY_ENTRY_SUFFIX=_slots REPLAY_SYNC_BASE=1 \
  REPLAY_BULK_COPY=true REPLAY_SLOT_PIPELINE=true REPLAY_EXTRA_FLAGS=-DKDA_SLOT_SPARSE_TRACE \
  bash tests/compile/build_c32_replay_trace.sh
$PY tests/decode_chunk_kda_c32_slots_trace.py trace-b-v1/h4-long.json trace-b-v1/h8-long.json
$PY tests/report_chunk_kda_c32_slots.py .
```

Local evidence root: `C:/Users/w00929470/Documents/ChatGPT/flan/outputs/chunk-kda-c32-design/slots-b-20261204/`; `evidence/verified-report.json` retains every sample/min/median/max, FP64 metrics and checks. `evidence-v1.tar.gz` preserves the initial batch; final `evidence-v2.tar.gz` and `archive-receipt-v2.json` include reverse-order confirmation, corrected observation-v2 traces and the introducing source. Both archives are locally hash-verified against every manifest member. Parsed component simulator archive SHA256 `42bc5142e64badd699e40d9ca3dad54ad19076be97d194be9e146e47f663812b`. Final archive receipt is authoritative for subsequent decoder/document-only updates.

## Retention and next decision

Keep the B source/object checkpoint and all original/A-only switches. Small credible H gains and three reverse-order-confirmed H4 full cases are useful. H8-long-varlen is not promoted after failed reproduction; neither are the other unconfirmed/noisy cases. Public routes remain untouched; private selector can choose original, A-only or A+B.

This completes the implemented B slot protocol and this experiment’s measurement loop, **not** the 1.8× objective or exact A5 four-chunk pipeline. New banks remove real alias barriers, but Ccorr/Y/state mathematical dependencies, the Y L1 exclusion and A3 GM bridges remain. Current evidence does not justify double-head or another blind barrier sweep. Next decision should use the retained B baseline and a focused real full-consumer completion/bridge diagnosis with trace dumping outside measured spans (version2 excludes it from the standard state interval), rather than extrapolating the tiny component windows or the disturbed ~500tick sample. No new structure is started in this turn.
