# P/C M/A-ready 改为 GM 代际：单变量验证

前一 [factor-ready 代际版](pc-factorepoch-a2-measurement-2026-12-03.md) 已在 A2 八项 FP64 与完整调用采样闭环。本轮只把 producer 的 owner AIV 对 consumer 同 lane 的 M/A-ready `IBSet/IBWait` 改为独立 bypass GM epoch；factor-ready 与 FREE epoch、task-done IB、数学、分核、四槽和发布时点均不变。公众默认仍是单组 C32，C64/CP 回退仍在。

`slot × producer AIV index` 的 M/A epoch 每项独占128B，放在 factor epoch 之后；旧 solve IB 区保留为未用 A/B 空间。consumer 两条 AIV 中仅 `lane==bank` 的 owner 等待对应 producer owner 的代际，另一 lane 仍与其一起完成 S4，最终 `VecReady1` 的组内计数顺序不变。producer 在完整 `SolveScore32` 后，将 M 与 A 两块 GM 写完并等待 `MTE3_S`，再通过 `WriteGmBypassDCache<int32_t>` 发布代际，随后 `DataSyncBarrier<DDR>`。consumer 看到代际才发布 M/A-ready 给本组 AIC；原有 AIC 读取 M/A 的 `VecReady1` 仍保留。

每 task chunk `j` 的 solve 期望代际为 `solveBase+floor(j/4)+1`；每个 slot 固定由奇偶 owner lane 写，task 完成后 `solveBase+=chunks/4`，跨三段任务单调。初次零值只由对应 producer lane 写，在已有全组 `SyncAll` 前完成；slot 重用仍须等待 FREE epoch。当前 host 为四个 solve epoch 额外预留 `512B × AIV count`，整个 flag 区为 `1824B × AIV count +128B` 对齐余量；实际旁路写地址始终在独立128B段首4B。标量 DSB 只完成标量 GM 写，不用于代替 M/A 的 MTE3 完成事件。task-done 的 `IBSet/IBWait` 频率仅在三段任务边界，未在本轮改动。

私有 A2 Ascend910B3/CANN9.2.0 用 `-j16` 编译，wheel SHA256 `a22c0576a97e6c5b109e1bf980e6bbb2f2c4c4b95a9c31c7fd1bf2af0015804b`。Python FP64 八项归一化 RMSE 与 factor-ready 版逐项完全相同：定长 `0.004135899/0.004228325/0.004208981/0.004140406`，三段变长 `0.004135499/0.004228193/0.004208493/0.004140381`，非有限值均为零。

msprof 对完整调用每项预热1次、采样2次，取 `Task Duration(us)` 中位数。定长与 factor-ready 版均在 A2 card5，三段变长均在 A2 card4；C64 V2 使用同 wheel、同随机输入重新采样并合计 Prepare+FwdH+Finalize 三条 task；C32 候选每次一条 `ChunkKdaFwdFused` task，定长 Block Num H4/H8 为8/16，三段变长为16/20。固定稳定单组的同 card 八项在 [FREE 前移测量](pc-freeearly-a2-measurement-2026-12-03.md)，没有将后续 wheel 的 pivot 单组冒充固定稳定版。

| 路径 | H | T | C64 µs | factor-only µs | +solve epoch µs | C64/候选 | 候选/factor-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4 | 16384 | 2258.03 | 2954.25 | 2903.43 | 0.778 | 0.983 |
| 定长 | 4 | 131072 | 19148.01 | 24939.24 | 24508.78 | 0.781 | 0.983 |
| 定长 | 8 | 16384 | 2924.97 | 3082.88 | 3034.05 | 0.964 | 0.984 |
| 定长 | 8 | 131072 | 23364.08 | 25066.25 | 24530.99 | 0.952 | 0.979 |
| 三段变长 | 4 | 16384 | 1896.72 | 1882.27 | 1853.68 | 1.023 | 0.985 |
| 三段变长 | 4 | 131072 | 16371.82 | 15660.18 | 15288.74 | 1.071 | 0.976 |
| 三段变长 | 8 | 16384 | 2711.61 | 2736.77 | 2644.45 | 1.025 | 0.966 |
| 三段变长 | 8 | 131072 | 22166.43 | 21978.22 | 21427.60 | 1.034 | 0.975 |

solve-ready 改协议再快约1.5–3.4%。四个三段变长 case 已达到阶段 1×，四个定长仍慢于 C64；八项都远低于最终 `C64/C32≥1.8`。热循环跨组 IB 已移走，但该结果并不说明所有 IBSet 原调用时间都可省；S0 两 lane 重复完整 gate 与串行 factor 工作、consumer S3–S8b 仍需结构性优化。原始 CSV/日志在 A2 私有 `msprof-solveepoch-a2-card5-dense/`、`msprof-solveepoch-a2-card4-varlen/`；本地 summary `outputs/chunk-kda-c32-design/solveepoch-{dense,varlen}-summary.json` 含两次样本及实际 CSV 路径。
