# G4 score/inverse/projection: A3 results, 2026-12-05

G4 A and B are fully implemented and measured. Proposed private selection: A on five cases; exact current G3/G1 on the other three. H8 short varlen A remains a low-confidence optional experiment. B is retained as a complete negative result, with no case selected. Coordinator review is pending; public routing is unchanged. The 1.8× full-forward target is not reached.

The base is c41db10b. “G1” in historical JSON is the **current frozen per-case G3/G1 selection**, not uniformly G1: G3 on H4 short dense/short var/long dense and H8 short var only. Separate dgl_ab_on/off objects preserve that distinction. No G2 epochs, P12 contribution, additional cores or changed consumer math are included.

## Full-call paired results

A3 Ascend910_9362, CANN 9.3.0.P009, physical13 (card6 Chip1), ABI14 explicit sync base. Release O2, warmup2/repeat5, attention-only final-state export disabled on both sides. C32 is one MIX task/launch; C64 is seven ordered Prepare/H/Finalize triplets with the final five per-call sums used. Task Duration below is median µs; every sample/min/max and wall/timing windows are retained separately in summary/individual JSON and raw CSV.

|Case|Current µs|A µs|C64 full µs|A/current forward|A/current reverse|B/current|C64/A|Proposed|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|h4-t16384-dense-gl_base_on|1985.119|1971.339|2432.449|0.993058|1.001694|1.339149|1.2339|current|
|h4-t16384-varlen-g_ab_on|1623.392|1581.192|2054.881|0.974005|0.975450|1.105496|1.2996|A|
|h4-t131072-dense-dgl_ab_on|15287.526|15048.981|19807.975|0.984396|0.983990|1.279843|1.3162|A|
|h4-t131072-varlen-old_base_off|14912.698|14675.573|16821.897|0.984099|0.985152|1.094075|1.1463|A|
|h8-t16384-dense-dgl_ab_off|2643.533|2563.291|3060.561|0.969646|0.967025|1.098472|1.1940|A|
|h8-t16384-varlen-l_ab_on|2305.646|2293.285|2828.377|0.994639|0.990767|1.098518|1.2333|current; A low-confidence opt-in|
|h8-t131072-dense-dgl_ab_off|21058.321|20458.349|24128.402|0.971509|0.971514|1.096815|1.1794|A|
|h8-t131072-varlen-old_base_off|21001.459|20917.358|22472.669|0.995995|0.996689|1.090502|1.0744|current|

H4 short dense fails reverse confirmation (A/current 1.00169), so its first 0.69% gain is not promoted. H8 long varlen shrinks to 0.058% in the third bracket and is not promoted. H8 short varlen is positive in three directions (~0.34–0.92%) but close to noise; it is optional, not one of the five proposed defaults. H4 long varlen is ~1.5% positive both directions but contains an outlier/overlapping sample ranges; preserve that uncertainty for coordinator review. Five proposed A gains are ~1.5–3.3%; no aggregate speedup is claimed.

B/current is 1.09–1.34 in all eight cases. Earlier solve/M-A publication delays the six-factor/full-factor completion needed by D/E; the complete pending protocol is correct, but this ordering worsens FULL. This is not a failure inferred from A or a flag-only experiment.

## Precision and coverage

A/B each pass eight model outputs and final states against exact current and original trusted paths using contiguous uint8 views (including signed zero), and all-T 29KiB factor records. Sixteen additional all-T score checks on A3 compare 24KiB score operands plus actual 8KiB FP32 S1 score results per (head,chunk), baseline/capture/prepare independently poisoned and SHA-equal. The same sixteen score checks pass separately on A2 910B3/CANN9.2.0. Validation-only score buffers are outside the hot four-slot workspace.

The original mixed_tolerance_bm output rule and input range are unchanged. Fresh direct CPU FP64/mixed validation is rerun for both H8 dense lengths for each A/B (four fresh rows); the other six per candidate use exact uint8 identity plus frozen CPU receipts whose loaded original-object hashes match. Thus all eight outputs retain the original mixed pass, not a newly chosen NRMSE gate. NRMSE/maxabs/nonfinite are in each row below/JSON. Original auxiliary exported FP32-state strict mixed still fails; finite and exact equality to the original state do not turn that auxiliary test into a pass.

64 short/init cases cover 1/2/3/5/9/16/21 chunks, legal random nonzero initial state, native/quartet, multi-wrap, counter15 transitions, varlen task reuse, no-prefetch, poisoning and output drain. Quartet nonzero initial state is still unsupported. A-short-v1 lost msprof raw output after all30 numerical JSON completed; these are correctness-only receipts, not valid performance.

A3 component:24 patterns/configurations×6 launches=144. A2 independently repeats144. Pure uint32 Copy is checked on ±0, basis across16, unique codes, random/extreme Q≠K; six factors/M/A/norm cache and a VUb boundary canary are uint8-equal. A2 receipts count both signs of zero in actual FP32 norm buffers. Synthetic S2 uses real SolveScore32 scratch but deterministic scores; it is a lifecycle component, not an S1/performance surrogate.

|Case|Output NRMSE|maxabs|State NRMSE|maxabs|Output/state nonfinite|Original output mixed|
|---|---:|---:|---:|---:|---|---|
|h4-t16384-dense-gl_base_on|0.0041943|3.169676e-05|0.0036506|0.00029857753|0/0|pass|
|h4-t16384-varlen-g_ab_on|0.0041355|3.1901656e-05|0.0034030|0.00035440744|0/0|pass|
|h4-t131072-dense-dgl_ab_on|0.0043383|4.1920958e-05|0.0038579|0.00046873799|0/0|pass|
|h4-t131072-varlen-old_base_off|0.0042282|3.5837611e-05|0.0035522|0.00047621298|0/0|pass|
|h8-t16384-dense-dgl_ab_off|0.0043107|4.2711129e-05|0.0038279|0.00042244089|0/0|pass|
|h8-t16384-varlen-l_ab_on|0.0043048|4.2711129e-05|0.0038194|0.00051976672|0/0|pass|
|h8-t131072-dense-dgl_ab_off|0.0042035|4.1203422e-05|0.0036593|0.00053937135|0/0|pass|
|h8-t131072-varlen-old_base_off|0.0041404|5.4047849e-05|0.0034214|0.00044272787|0/0|pass|

## Mechanism, completion evidence and limits

A saves FP32 half0 Q/K in producer-private StateUb[0,16)KiB, emits all32 score operands, then computes both projection halves. B saves both halves in [0,32)KiB, holds one pending job per lane, performs original S2/real M/A store/solve publication, then both projections/full-factor/capture. No casts, extra normalization, changed inverse/MMAD or new notification are used. UB stays180KiB and the original four GM slots/consumer state do not move. See score-order-design for exact intervals and four-job schedule.

Final trace v5 uses independent padded128B GM rows keyed by seq/head/group/lane/chunk. Twelve decoded datasets include nine long baseline/A/B; all output/state/whole-T fields and ring suffix are uint8-identical. It records actual V_S, MTE2_S, FIX_S, MTE3_S completion observations and cache lifetimes, not just issue. Actual full S1 completion notifications are observed between A projection probes in26/36 H4long,52/72 H8longdense,140/216 H8longvar samples; first-KK notifications in28/36,59/72,172/216. These are perturbed completion-observed windows, not exact busy overlap percentages. Baseline zero counts mean that it has no combined two-half projection probe, **not** that old half1 projection/S1 never overlapped.

Nine off/trace/off paired diagnostics quantify instrumentation overhead: A+1.3–6.9%, B+3.3–4.7%, control+0.6–5.2%. Therefore local phase medians explain ordering only; do not sum them, subtract cross-core timestamps, or treat them as uninstrumented service bounds. v2 A21/22 were overwritten and excluded; v4 full-header publication disturbed S1 and is historical only. v5 publishes minimal words before deferred full-header storage. Decoder verifies all expected records and same-lane cache intervals. No new integrated instruction-bin/simulator trace was collected or claimed.

Production disassembly dgl_ab_off FULL: baseline/A/B static VCOPY.b32 sites0/12/24; MMAD36/36/36, FIX72/72/72, LOAD_2D328/328/328. Static sites are not dynamic per-call instructions. Each job copies16KiB(A) or32KiB(B) of norm values, adding equal UB read/write traffic but no hot GM bytes. H/HO ratios remain around1.0; this improves Prepare ordering, not the recursive core. Sixty fresh A/B recompiled objects match all measured production objects exactly.

A5 reference remains actual arch35 vec_prepare_g3/inv1/inv2 dispatcher: score/inverse/projection stages can overlap with independent jobs. G4 implements one bounded fixed-P/C ordering mechanism with original math, not the full same-MIX A5 four-chunk pipeline. Y/E residency, gamma prework and consumer slots already existed and are not new G4 gains.

## Reproduction and evidence

Private A3 root /data/codex-kda-c32-g4-20261205; A2 root /home/chenlinxin/codex-kda-c32-g4-20261205. Neither shared venv/OPP nor public support guards were modified. See artifacts JSON for final archives/source hashes, object manifest and local absolute paths. Source tar plus build scripts preserve all six accepted-G3 configurations and five modes. G4 order0/1/2 is compile-time default0; runtime selection JSON is private guidance and does not change public routing.

Build: source P009 set_env.sh; G4_ORDER=1 G4_BUILD_DIR=a-v1 bash tests/compile/build_c32_g4.sh (B=2, control=0). Each30-TU build uses all available parallel cores. Run commands are archived run-primary-v3.sh, run-final-validation-v4.sh, run-final-trace-v5.sh and run-perturb-v7.sh. Profiling runner records exact entry names, physical mapping, loaded hash and PID/timing windows. c32_profile_guard rejects foreign/unknown tasks, including blocked b-short-v1/a-natural-long-v3/a-perturb-v6 attempts. Only those aborted batches are invalid, not silently rescued after the foreign PID disappeared.

Offline: report_chunk_kda_c32_g4.py <A3> --a2 <A2> --source-root <repo> --output audit.json; decode_chunk_kda_c32_g4.py <A3> --version v5 --output decoded.json. Archives retain every sample/min/median/max, raw CSV, wall, commands, score hashes, prepared stream/trace bins, original failed logs, object/shim hashes and C64120-file manifest check.

Static operator-review:188 completed issues/21 rules covered. Six inherited errors (four public host report exits and missing canonical docs/api.md,docs/design.md) plus two README warnings remain unchanged from the base; no public-file cleanup is mixed into this private experiment. Scope review covers producer StateUb privacy, pending prefix/cache lifetime, original counters/epochs, capture relocation, task drain and default0 rollback.

Stop at G4 closure for coordinator review; no G5 or new kernel experiment starts in this turn. All own build/profile jobs have completed. The next approved roadmap stage is G5 only after review; this report does not declare final1.8× or all A5 mechanisms complete.
