# BF16 GM bridges / early scaled-state results

Checkpoint from65bca37b, mathematical/output-lag reference9afa2b23 and slots6069d0ab. This closes the D/Early/Delta experiment, not the1.8x objective. All kernels remain private14-argument explicit-sync-base opt-ins; public/default/C64/CP unchanged. No doublehead, W/U, state format change or extra production launch.

## Actual changes and precision contract

- D_BF16 is one original ND Fixpipe F322BF16 and half-sized AIV input DMA, independent BF16 staging W+68KiB followed by FP32 Cast. Record offsets/value-part reservations unchanged. Delta initially FP32.
- EarlyGamma issues Brcb/Cast/Mul after VecReady1 and FREE/DDR publication, before Delta wait. FP32 scaled state remains W+[32,64)KiB, rowScale+[64,66), Delta FP32 destination+[0,32), separate BF16 staging+[68,84). Original Add→BF16 state and StateReady complete store remain. No FMA; same dtype output/state bytewise.
- Delta_BF16 subsequently changes only original Delta ND Fixpipe and input DMA/Cast; L0C accumulation remainsFP32, no partial state or extra FIX. A3-specific tradeoff: A5 Delta isFP32. Logical head bridge read+write240→224KiB(D-only)→160KiB(both), not a claim about measured HBM traffic.
- Configs: base=FP32 D/Delta late gamma; d=D_BF16; g=Early; dg=both; l=Delta_BF16; gl=Delta+Early; dl=bothBF16 late; dgl=bothBF16+Early.
- Original fixed case generator/template508 input expressions match replay factory bytewise on representative H4T16dense/H8T128var; CPU reference SHAfe350a6ac48d045ee32175e37e6e4fe8fed18872c86d7c9ab73c8d1477812a39. No input/seed/normalization/tolerance change. Varlen `[0,T/8,3T/8,T]`.
- Plain Python calls the original installed SingleBenchmarkAccuracyCompare, the executor compatibility mapping for mixed_tolerance_bm. HIGH_PRECISION, compute_times=None, small_value=1; BF16 error threshold0.00396728515625, error-balance0.0078125; FP32 threshold6.103515625e-5. Actual binary hash/defaults in every precision JSON. CPU FP64 golden castFP32 perexecutor; DUT output keepsBF16. No ATK task/runner.
- Eight contractual outputs pass original mixed rule for original, C64, all3 phase1/2 and all6 phase3 configurations; nonfinite output/state=0. ExportedFP32 state **auxiliary comparison fails the strictFP32 rule already for original V2**, and remains reported false for new variants. Fixed model cases set output_final_state=false: never mislabel this auxiliary failure as pass or change its threshold. NRMSE/maxabs for every output/state retained in JSON.
- D and both-bridge layout16+16 cases,24 short recurrence cases(2/3/5/9,nonzero legalV128/quartet originalzero),8 real MIX Y/Delta/state component cases(9iterations),3 H8long extra stress(originalnonzero,weak-decayzero/nonzero) all pass their stated gates. Extra stress changes dt_bias by-6 only in separately labeled runs, never substitutes for fixed8. Weak-stress output NRMSE up to0.0055643 vs original~0.0052003; original mixed gate still passes.

## Measurement scope

Ascend910_9362 A3, CANN9.3.0.P009, root@199.211.3.2, physical15=NPU7 Chip1. Release-O2,dav-c220. Warm2/repeat5, TaskDuration median/min/max/all samples. No trace in formal timing. C32 one MIX launch, C64 three consecutive tasks summed percall before statistics. Timing final-state export false on both; correctness exports C32 state separately. Every formal row has valid pre/during/post PID ownership guard. C64 installed package/library/OPP search order and hashes unchanged before/after. Wall separate. H-only fixed mapping includes idleproducer groups/fullT unique factor flow, not a universal lower bound; FULL−H is not pure Prepare cost.

## Core factorial (median us)

| Stage / case | base | variants | base again |
| --- | ---: | --- | ---: |
| core-v1 h4-t131072-dense | 15609.268 | d=15559.729, g=15039.100, dg=14972.000 | 15606.689 |
| core-v1 h8-t131072-dense | 20201.697 | d=20111.538, g=19022.240, dg=18906.662 | 20194.757 |
| core-v1 h8-t131072-varlen | 18035.660 | d=17915.022, g=16990.660, dg=16857.583 | 18034.120 |
| delta-core-v1 h4-t131072-dense | 15667.247 | g=15087.438, dg=15023.780, l=15297.554, gl=14693.347, dl=15197.917, dgl=14622.608 | 15663.787 |
| delta-core-v1 h8-t131072-dense | 20903.122 | g=19697.566, dg=19550.889, l=20147.698, gl=18944.742, dl=19899.283, dgl=18663.567 | 20902.823 |
| delta-core-v1 h8-t131072-varlen | 18413.192 | g=17347.494, dg=17200.476, l=17740.006, gl=16687.207, dl=17620.268, dgl=16551.449 | 18409.772 |

Early alone reduces core~3.7–5.8%; dgl~6.7–10.7%. This is not full-forward speedup.

## Complete FULL / C64, phase1/2 (median us)

| Case | base | d | g | dg | old | C64 full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| h4-t16384-dense | 2142.858 | 2133.797 | 2084.499 | 2064.898 | 2179.537 | 2405.712 |
| h4-t16384-varlen | 1809.584 | 1809.084 | 1802.624 | 1807.483 | 1867.802 | 2025.880 |
| h4-t131072-dense | 17026.260 | 16991.580 | 16700.967 | 16660.267 | 17286.094 | 19798.124 |
| h4-t131072-varlen | 14887.943 | 14892.123 | 14876.663 | 14881.503 | 14891.163 | 16745.765 |
| h8-t16384-dense | 2970.361 | 2974.980 | 2957.901 | 2967.861 | 3000.320 | 3060.360 |
| h8-t16384-varlen | 2601.308 | 2605.068 | 2610.068 | 2603.048 | 2636.347 | 2851.002 |
| h8-t131072-dense | 23859.624 | 23868.403 | 23840.524 | 23878.003 | 23897.643 | 24154.117 |
| h8-t131072-varlen | 20850.643 | 20855.343 | 20889.663 | 20863.523 | 20935.122 | 22558.989 |

## Complete FULL / C64, independent Delta experiment (median us)

| Case | base | g | dg | l | gl | dl | dgl | old | C64 full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| h4-t16384-dense | 2156.177 | 2087.938 | 2069.399 | 2111.318 | 2036.839 | 2098.179 | 2036.899 | 2188.097 | 2429.713 |
| h4-t16384-varlen | 1780.504 | 1771.525 | 1777.645 | 1777.325 | 1774.345 | 1779.945 | 1772.904 | 1880.122 | 2050.319 |
| h4-t131072-dense | 17030.660 | 16784.225 | 16740.466 | 16781.605 | 16632.128 | 16743.625 | 16580.529 | 17293.714 | 19772.165 |
| h4-t131072-varlen | 14890.783 | 14890.242 | 14895.962 | 14889.083 | 14865.923 | 14883.982 | 14871.083 | 14902.382 | 16806.504 |
| h8-t16384-dense | 2976.141 | 2969.061 | 2973.100 | 2978.701 | 2969.420 | 2972.381 | 2974.080 | 3008.140 | 3070.239 |
| h8-t16384-varlen | 2598.288 | 2603.408 | 2600.928 | 2592.389 | 2603.708 | 2591.688 | 2595.448 | 2608.268 | 2871.382 |
| h8-t131072-dense | 23926.822 | 23894.063 | 23896.903 | 23908.842 | 23861.003 | 23882.023 | 23866.583 | 23959.942 | 24128.378 |
| h8-t131072-varlen | 20923.322 | 20969.001 | 20952.361 | 20944.362 | 20962.261 | 20935.322 | 20926.702 | 20993.141 | 22442.691 |

Core gains mostly fail to move H8 FULL. The exposed recurrence completion chain is shorter, while complete scheduling has another gate; FULL−H alone does not establish that gate is allproducer. Next work must measure actual factor/solve supply and FREE backpressure.

## Reverse-order confirmation against exact prior selected baseline

| Case / candidate | candidate | prior | candidate again | ratios | retained |
| --- | ---: | ---: | ---: | --- | --- |
| h4-t16384-dense / gl | 2020.199 | 2085.959 | 2021.619 | 0.968475/0.969156 | yes |
| h4-t131072-dense / dgl | 16476.871 | 16775.425 | 16480.611 | 0.982203/0.982426 | yes |
| h4-t16384-varlen / g | 1767.205 | 1772.245 | 1767.925 | 0.997156/0.997562 | yes |
| h4-t131072-varlen / gl | 14838.803 | 14870.863 | 14842.463 | 0.997844/0.998090 | no: small/overlapping samples |
| h8-t16384-dense / g | 2965.381 | 2980.640 | 2968.921 | 0.994881/0.996068 | no: small/overlapping samples |
| h8-t16384-varlen / l | 2583.169 | 2642.428 | 2582.288 | 0.977574/0.977241 | yes |
| h8-t131072-dense / gl | 23807.645 | 23856.024 | 23803.565 | 0.997972/0.997801 | no: small/overlapping samples |
| h8-t131072-varlen / dgl | 20879.003 | 20893.303 | 20873.003 | 0.999316/0.999028 | no: small/overlapping samples |

The retained four include a small reproducible H4short-varlen Early gain; its ranges overlap and are not a formal significance claim. Otherfour keep exactold fallback despite directionally positive small medians. All candidate artifacts stay opt-in. No cross-session C64 ratio is constructed from these confirmation times.

| Case | selected private strategy | same-session C64/selected |
| --- | --- | ---: |
| h4-t16384-dense | gl | 1.1929x |
| h4-t16384-varlen | g | 1.1574x |
| h4-t131072-dense | dgl | 1.1925x |
| h4-t131072-varlen | old | 1.1278x |
| h8-t16384-dense | old | 1.0206x |
| h8-t16384-varlen | l | 1.1076x |
| h8-t131072-dense | old | 1.0070x |
| h8-t131072-varlen | old | 1.0690x |

## Actual overlap / completion evidence

Independent GM trace keeps(seq,head,group,lane,chunk) unique, includes true MTE2_S Delta-arrival observation and MTE3_S state-write observation. Every traced FULL/HO/H is bytewise its **same-dtype production** counterpart. Added V_S observation is after Delta arrival; early scaling issued before original wait, no forced early drain. H4long FULL tail after DeltaMTE2 observed: base25tick→g18/dg19; H8longvar base42→g28.5/dg29. Gamma completion observation wait median1tick. D-wait-issue→Ccorr complete remains~21/36ticks. These are fence-perturbed local elapsed upper bounds, not busy, not cross-core subtractions, and no pure-math attribution.

The Y/Delta/Gamma-state **component** simulator completes for late andearly: allthree tracks active,3iterations,6MMAD. `gamma-component/simulator/visualize_data.bin` and `gamma-component-late/simulator/visualize_data.bin` in the output root. Same singlehead/twoAIV component kernels passed real9iteration CPU/state and early/late bytewise checks. Supplied M/Ccorr/Kres are component inputs; it omits Prepare,D/Ccorr generation,output and multicore producer pressure, hence is not fullKDA or its performance.

Model common-time trace: bothAIVs early scaled-state VMUL intervals overlap DeltaMMAD by0.080541us and DeltaFIX by0.029189us eachiteration; late overlap0. BF16→FP32 prep Cast/Brcb also overlaps Y. Two same-pipe Mul intervals are unioned, never treated as twoVector engines. Simulator reports earlyCube8.69/Vec7.42–7.43us vs late9.43/8.16–8.17us, including startup/drain: **not** production speedup. No full-fused instruction bin is claimed. Original fullH simulator failure from B is not relabeled successful.

## Provenance / reproduction

Private root `/data/codex-kda-c32-bridge-20261204`; original/A/B artifacts preserved read-only in priorroots. `source-dg-v2.tar` SHA440227770a73cbe652f19e587aef41cd29c0c0a3eba42432e949dae45ab9846a freezes phase1/2. Final21 Delta objects freshly rebuilt byte-identical. Disabled new variables produce identical instruction words to B; ELF hashes differ due template symbol metadata, so exact frozen B objects remain the fallback. Runtime loaded paths/entry/hash captured in everycase; source/ELF/CSV/bin/full samples and original comparator policy are archived.

Local `outputs/chunk-kda-c32-design/bridge-bf16-20261204/bridge-evidence-v1.tar.gz`, SHA5dc6b9ad460cc8fa1b4263b1f349123370f2a6e3aa42e3af9ee99ade46d229c5; 1181 manifest members locally verified. Source archive SHAde8c7a5a1d6582f65001a4eca73f019121036303749a4e16f9a90adb45633374. Tracked `evidence/bridge-verified-results.json`, `bridge-artifact-receipt.json` and selection JSON retain the full data.

```bash
source /usr/local/Ascend/cann-9.3.0.P009/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=15 OMP_NUM_THREADS=1
BRIDGE_BUILD_DIR=bridge-v2 bash tests/compile/build_c32_bridges.sh
BRIDGE_BUILD_DIR=delta-v1 BRIDGE_CONFIGS="base g dg l gl dl dgl" bash tests/compile/build_c32_bridges.sh
# tests/profile_chunk_kda_c32_bridges.py --help: original/A/base/bridges, core or --full, accuracy before msprof
# tests/report_chunk_kda_c32_bridges.py <extracted evidence root>
# Original comparison is imported; no ATK task is launched.
```

Next authorized work is H8dense supply diagnosis then a bounded12P+8C pool (20resident MIX) if evidence supports it. It must preserve same-dtype math and state ownership, original/B/bridge fallback, not assume the FULL−H difference is removable Prepare.
