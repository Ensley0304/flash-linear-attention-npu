# G5 staged next inputs: device closure 2026-12-05

Both policy1 (AD+AE) and policy2 (AD+AE+AK) are implemented and validated, including cold/steady/tail, H-only and old Slots=false paths. Proposed private changes: policy1 for H4 short varlen, C1-only slots policy0 for H4 long varlen, policy2+slots for H8 long varlen. The remaining five cases keep exact G4 selection. These are small fixed-core gains for coordinator review; public policy remains0, no public router changes, no G6. Full1.8× is not achieved.

The base is4f4949b9/1605489d with the accepted five G4 A/three current tuple, not uniformly G4 order1 or G3=true. Historical JSON keys G1/G4 now mean **exact G4 current/G5 candidate**. Keys contain cfg, G4 order, slots and policy; old_base_off_o1 is H4 long var, old_base_off_o0 H8 long var. All d/g/l/bulk/FastConsumer/lag flags and core mappings remain fixed.

## Formal paired FULL, policy1 and policy2

All primary data: A3 Ascend910_9362 physical15=card7 Chip1, CANN9.3.0.P009, ABI14 explicit hardware sync base, O2 trace-off, warmup2/repeat5. Attention-only final-state export disabled on both sides. C32 is one MIX task per launch; C64 each call is the ordered Prepare/H/Finalize three-task sum, last five of seven calls. Every sample/min/median/max, bracket, wall and PID window is retained in raw JSON/CSV.

|Case|P1 current→candidate µs|P1/current F / R|P2 current→candidate µs|P2/current F / R|C64 full µs P2 session|C64/P2|
|---|---:|---:|---:|---:|---:|---:|
|h4-t16384-dense-gl_base_on|1975.801→1977.320|1.000769 / not repeated|1974.940→1976.901|1.000993 / not repeated|2418.932|1.2236|
|h4-t16384-varlen-g_ab_on|1593.688→1590.568|0.998042 / 0.997136368865702|1593.608→1591.268|0.998532 / 0.999221762554174|2024.219|1.2721|
|h4-t131072-dense-dgl_ab_on|15221.696→15239.516|1.001171 / not repeated|15197.556→15227.195|1.001950 / not repeated|19821.204|1.3017|
|h4-t131072-varlen-old_base_off|14886.462→14792.345|0.993678 / 0.9909979128411806|14937.602→14748.725|0.987356 / 0.9907382170796062|16739.545|1.1350|
|h8-t16384-dense-dgl_ab_off|2561.789→2558.929|0.998884 / not repeated|2565.128→2566.768|1.000639 / not repeated|3056.839|1.1909|
|h8-t16384-varlen-l_ab_on|2311.474→2295.994|0.993303 / 0.9993800355737333|2305.854→2301.994|0.998326 / 1.0065196718896676|2861.522|1.2431|
|h8-t131072-dense-dgl_ab_off|20445.971→20447.632|1.000081 / not repeated|20430.951→20457.491|1.001299 / not repeated|24142.958|1.1802|
|h8-t131072-varlen-old_base_off|20889.603→20867.703|0.998952 / 0.9966117885240826|21088.459→20853.783|0.988872 / 0.9959556697778965|22302.774|1.0695|

H4 short varlen policy1 ratios are .998042 forward, .997136 reverse, .996151 in an extra adjacent reverse confirmation (last candidate bracket also below current). Gain ~0.2–0.4%, sample ranges overlap; propose a small medium/low-confidence private gain, not a large speedup. Policy2 short-var gains are smaller, H8 short-var fails policy2 reverse and policy1 shrinks to noise; retain current there. Dense gains do not survive direction/control consistency, so all four dense cases retain exact G4.

H8 long varlen policy2/current is .988872 forward, .995956 reverse, .972780 extra reverse (last candidate .972420). Direction repeats, magnitude varies0.4–2.7%, medium confidence. C1 alone is inconsistent across rounds (even1.001152 in isolated reverse), so do not promote its standalone gain there. Policy2/C1 is consistently about .99745–.99816 across four same-row comparisons. Propose the complete C2 route with exact C0 fallback; do not present2.7% as guaranteed or all attributable to new prefetch.

## C0/C1/C2 attribution on the two old paths

C0 is exact G4 serial8/32KiB L0. C1 is slots26/56KiB with G5 policy0. C2 adds policy1/2. All three share original core mapping, G3/G4 order, dtype and lag tuple. C1/C0 includes the existing B input-copy/slot protocol and must not be called G5 prefetch gain.

|Case/session|C1/C0|C2/C1|C2/C0|
|---|---:|---:|---:|
|h4-t131072-varlen-old_base_off p1-eight-v2|0.990659|1.003047|0.993678|
|h8-t131072-varlen-old_base_off p1-eight-v2|1.001508|0.997448|0.998952|
|h4-t131072-varlen-old_base_off p2-eight-v2|0.986989|1.000372|0.987356|
|h8-t131072-varlen-old_base_off p2-eight-v2|0.990826|0.998027|0.988872|
|h4-t131072-varlen-old_base_off p1-reverse-v2|0.988859|1.002163|0.990998|
|h8-t131072-varlen-old_base_off p1-reverse-v2|0.999059|0.997551|0.996612|
|h4-t131072-varlen-old_base_off p2-reverse-v2|0.988172|1.002597|0.990738|
|h8-t131072-varlen-old_base_off p2-reverse-v2|0.997794|0.998158|0.995956|
|h4-t131072-varlen-old_base_off p1-oldcore-v3|0.989912|1.001954|0.991846|
|h8-t131072-varlen-old_base_off p1-oldcore-v3|0.974966|0.998300|0.973309|
|h4-t131072-varlen-old_base_off p2-oldcore-v3|0.987619|1.002100|0.989693|
|h8-t131072-varlen-old_base_off p2-oldcore-v3|0.994772|0.997518|0.992303|

H4 long varlen C1 alone is repeatedly ~0.9–1.3% faster, including isolated C1/current/C1 .986559/.98641. Both extra prefetch policies add~0.2–0.3% relative to C1, so choose C1 policy0 only. H8 long varlen C1 has considerable between-round variation; its favorable single rows are not independently promoted. Supplementary oldcore-v3 rows include C1 H and HO within the same session, preventing their layout/slot change from being attributed to G5.

The exact historical C0 H8-long-var binary has a different AIV byte stream from the current-source C1, so an additional C0-source control (same current code, original slots=false, policy0) is measured, not silently treated as slots-only. Same-row C0-source/C0, C1/C0-source, C2/C1 are H4 .997884/.990064/1.002583; H8 1.000657/.987305/.997222. Current-source serial versus slots AIV code is byte-identical for both controls, and all three policies have identical AIV code per tuple; thus G5 introduces no extra AIV code/spill. The raw advertised stack note is retained (.8000 bound), not mislabeled as an actual UB peak. No new explicit UB allocation beyond180KiB.

## H/HO and complete selection

H/HO use the original full-T unique29KiB read-only real-factor flow, same physical consumer mapping and real GM bridges/state recurrence. External capture is untimed; H-only does not load/cache AE. H/HO are diagnostics with idle producer groups, not a new mathematical W/U core or a universal throughput bound. All H/HO raw medians are retained; small mixed changes are not extrapolated to FULL.

|Case|P1 H/current H|P1 HO/current HO|P2 H/current H|P2 HO/current HO|
|---|---:|---:|---:|---:|
|h4-t16384-dense-gl_base_on|0.998991|1.001378|1.000559|1.000442|
|h4-t16384-varlen-g_ab_on|1.000372|0.999808|0.999403|1.001555|
|h4-t131072-dense-dgl_ab_on|1.001132|0.999928|1.000587|0.999999|
|h4-t131072-varlen-old_base_off|0.974646|0.945202|0.975568|0.943502|
|h8-t16384-dense-dgl_ab_off|1.000060|1.002020|1.000436|1.001084|
|h8-t16384-varlen-l_ab_on|1.000369|1.000009|1.000281|1.000063|
|h8-t131072-dense-dgl_ab_off|1.000161|1.001151|1.001214|1.000165|
|h8-t131072-varlen-old_base_off|0.974408|0.947448|0.975459|0.947389|

|Case|Proposed private choice|paired current µs|selected µs|C64 full µs|C64/selected|
|---|---|---:|---:|---:|---:|
|h4-t16384-dense-gl_base_on|exact G4|1975.801|1975.801|2432.311|1.2311|
|h4-t16384-varlen-g_ab_on|policy1|1589.828|1583.708|2088.959|1.3190|
|h4-t131072-dense-dgl_ab_on|exact G4|15221.696|15221.696|19859.923|1.3047|
|h4-t131072-varlen-old_base_off|C1 slots only|14943.101|14742.246|16772.585|1.1377|
|h8-t16384-dense-dgl_ab_off|exact G4|2561.789|2561.789|3057.199|1.1934|
|h8-t16384-varlen-l_ab_on|exact G4|2311.474|2311.474|2823.523|1.2215|
|h8-t131072-dense-dgl_ab_off|exact G4|20445.971|20445.971|24126.978|1.1800|
|h8-t131072-varlen-old_base_off|policy2+slots|21371.073|20789.345|22588.789|1.0866|

Each selection row is a complete same-chip paired session; no ratios combine physical13 exploratory data with physical15. P12 remains the frozen separate faster H8-dense branch, not part of this fixed-core table. No all-eight1.8× claim.

## Precision and lifecycle scope

Both policies each pass all8 model output/state via contiguous uint8 views against exact current and original trusted path, all-T projection/M-A/metadata fields and actual24KiB BF16 score operands+8KiB FP32 S1 result per real chunk. Sixteen independent score runs poison before both capture and Prepare; baseline/capture/prepare full-T hashes agree. No short ring is replayed as full T.

Original mixed_tolerance_bm output rules and input generator are unchanged. Two fresh direct CPU FP64 runs (policy2 H8 both dense lengths) give identical diagnostic values to the G4 fresh receipts, and original mixed output passes. Remaining model checks reuse frozen CPU receipts after strict uint8 identity and matching original-object hash; fresh versus reused is explicit. All output/state nonfinite counts0. Original auxiliary exported FP32-state strict mixed still fails; bytewise equality to it is not reported as a strict-state pass.

64 short/init cases cover1/2/3/5/9/16/21 chunks, four-slot multiple wrap, flag15 transitions, zero/legal random nonzero state, varlen task reuse, no-prefetch, output drain and poisoning. Quartet nonzero initial state remains unsupported. Two component rounds each10 patterns/width cases×6 target launches (60 each) validate supplied-factor real D→Ccorr→Y→Delta→state, both active AIVs and all three policies. The second round checks GM canary and V64 inactive output half. This one-physical-MIX component uses synthetic valid-shaped prepared factors, retains original init/sync and no producer epoch; it is not the complete P/C fused launch or real Prepare timing.

## Stage/event implementation and device evidence

See staged-inputs-design for the cold/steady0–3/job4/tail table, original resource ranges and last-reader edges. Production policy1/2 does Acquire+LOAD into existing AD/AE/AK, defers exactly one ready to real current consumption, skips duplicate Acquire/LOAD on cached paths. Real state L0B still loads only after StateReady, so Q cache does not authorize E on old state. Unexpected cache cancellation retires through MTE1_M→M_MTE1 before EndTask drain; ordinary tails have mask0. No new production event, epoch, buffer or global barrier. Y FIX all-L1 protection, Delta publication before next-factor wait, G3 M/A join and G4 owner/cache remain.

Final schema2 traces use18 samples (consecutive0–16 plus tail), padded128B GM words independent of math payload, keyed(seq,head,group,lane,chunk). Twelve long datasets cover all heads, both vector lanes, native/quartet, three-segment task reuse, fourth/fifth/ninth/fifteenth boundaries and tail. Decoder validates cache mask/generation, each logical operand LOAD exactly once over current+previous prefetch, and packed ready/consume/release counts0x010101 per slot. CAV Ccorr and state store use true existing/additional MTE3_S boundaries. AIC next-copy completion is observed by legal MTE1_MTE2→MTE2_S after real StateReady; timestamps are issue or completion-observed upper bounds, **not busy** or a cross-lane duration. This proves movement/ownership but does not supply an exact hardware overlap percentage.

Trace/off/off same-object pairs show~4.3–7.7% instrumentation overhead; all results/state/prepared fields stay uint8 equal. One original policy2/H4long trace had a real foreign paired_cp_weight PID on the chip: its performance is invalid, retained, and replaced only that row after source/object/shape/chip equality checks. trace-replacements.json and trace-invalid-originals.json make the exclusion explicit. Formal performance remains trace-off.

Historical trace-v1 did not compile because target HardEvent has no MTE1_S; corrected to supported MTE1_MTE2→MTE2_S. Trace-v3 missed sparse8/9/14/15/16 records (root cause unconfirmed) and is not the final complete sampling proof; continuous schema2 covers them and passes all expected-record checks. No production object changed for these diagnostic fixes.105 final Release objects plus10 source-codegen controls are byte-identical to their actually measured builds.

Actual disassembly21 full objects: per-tuple MMAD static sites remain36 or38 across policies; FIX static sites vary68–72 and LOAD_2D sites326–344 because placement/branch/unrolling changes. These are not dynamic counts. Source MMAD sizes/initialization/loops and quantization are unchanged; logical LOAD and token counters, device component and full uint8 gates validate dynamic work. Each full job still transfers three8KiB left operands, H-only two; only placement changes.

## Simulator, failures and reproduction

ascendc-pipeline-capture bounded attempts: first simulator harness had extra torch Fill launches and timed out with unknown instr->pipe. The second skips non-target fills, starts the selected real-MIX HO target and produces all three lane snapshots, but the model aborts with std::out_of_range4294967295/size3 near init. Parsing finished and a duration table exists, yet the application failed; simulator-status-final.json correctly marks incomplete. visualize_data.bin is an initialization snapshot, not four-chunk steady state. No further environment modification or false complete-bin claim.

p2-eight-v1 failed device initialization507033 before any kernel and is invalid, not a candidate deadlock. Successful physical15 retry is primary. p1-eight-v1 had a Python report-only key-shadow failure after raw collection; it was reparsed without device rerun and retained as exploratory physical13 evidence. Primary/fresh/confirm rows all have PID attribution and exact-name/raw sample checks.

Private root /data/codex-kda-c32-g5-20261205 on root@199.211.3.2. Source/loaded objects, ABI shim, commands, raw CSV/all samples, wall, hashes, diagnostics/bins, invalid attempts and C64120-file manifest are archived via artifacts receipt. build_c32_g5.sh runs35 translation units in parallel per policy; default0 rollback and exact G4 objects remain. report_chunk_kda_c32_g5.py/decode_chunk_kda_c32_g5.py provide offline verification. No wheel/public OPP installation, push or PR.

G5 is closed for coordinator review with no own background device work left. The next stage is only the separately approved G6; no new state math/format, P/C balance scan or double-head was started. Small selected improvements do not establish full A5 same-MIX alignment or final1.8×.
