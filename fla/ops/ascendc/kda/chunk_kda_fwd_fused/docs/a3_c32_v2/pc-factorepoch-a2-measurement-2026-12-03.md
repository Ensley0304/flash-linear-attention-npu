# P/C factor-ready 改为 GM 代际：单变量验证

基线为已验证的 [FREE 代际协议](pc-freeepoch-protocol-2026-12-03.md)。本轮仅将 producer 两条 AIV 对 consumer 两条 AIV 的每槽 factor/metadata-ready `IBSet/IBWait` 改为 bypass GM 单写者代际；M/A-ready 与 task-done 继续使用 IB，FREE 代际、S0–S8b、分核与发布时点均保持。公众默认单组 C32 及 C64/CP 回退不受影响。

每个 producer AIV lane 写自己四个 128B 对齐的 factor epoch，consumer 同 lane 只读；每个 epoch 区域只有一个写者。新区域放在原 ready/solver IB、FREE epoch 与 done IB 之后，原 factor IB 空间暂保留以便隔离 A/B，不与新标志别名。每 AIV flag 预算由 `800B` 增加为 `1312B`，host workspace 在原 128B 对齐余量外增加 `4×128B×AIV count`。factor 的六个 16 行 BF16 矩阵在 `PrepareFactors32` 内完成 MTE3 后才返回；当前与下一 chunk 的 metadata GM store 也各自等待 `MTE3_S`，之后才 `WriteGmBypassDCache` 发布 epoch 并 `DataSyncBarrier<DDR>`。consumer 看到 epoch 后才搬入 metadata，并在其本地 AIC/AIV 之间保留原 `VecReady0` 事件；标量 DSB 不代替 DMA 完成事件。

task 内 chunk `j` 的 factor 期望代际为 `factorBase+floor(j/4)+1`，task 结束后 `factorBase+=chunks/4`。所有受测 segment 的 chunks 为 4 的倍数，三段变长的 pair 两侧按相同 task 顺序更新 base，不重置，也不会把上一 task 的 epoch 当成新 factor。slot 再利用仍需等待独立的 FREE epoch，故 producer 无法在 consumer 完成旧 factor 读取之前写同槽下一代。首次零初始化仅由 producer lane 完成，并在原有单 launch `SyncAll` 之前以 `DataSyncBarrier<DDR>` 发布。

私有 A2 `Ascend910B3` / CANN 9.2.0 已使用 `-j16` 编译 wheel，SHA256 `bd432245952d2baed36de9054bce3cdb88e4c3bcfea77bd58bf74607043b03c3`。Python FP64 八项归一化 RMSE 与 FREE-only 基线逐项一致：定长 `0.004135899/0.004228325/0.004208981/0.004140406`，三段变长 `0.004135499/0.004228193/0.004208493/0.004140381`；各项非有限值为零。精度通过只证明本轮输入与同步路径，不能单独排除偶发跨核竞态。

`msprof --task-time=l0` 按完整调用 Task Duration 取预热1次、采样2次的中位数。定长在物理 A2 card5，三段变长在物理 A2 card4；factor epoch、上一 FREE-only 基线、固定稳定单组和 C64 均在对应同设备/同输入先后采样。C64 每次为 Prepare+FwdH+Finalize 三条 Task，factor epoch C32 每次一条 `ChunkKdaFwdFused` Task；实际 Block Num 定长 H4/H8=8/16，三段 H4/H8=16/20。固定稳定单组的同 card 八项见 [FREE 前移测量](pc-freeearly-a2-measurement-2026-12-03.md)，本表不把带 pivot 的新 wheel 单组路径冒称固定稳定版。

| 路径 | H | T | C64 µs | FREE-only µs | +factor epoch µs | C64/候选 | 候选/FREE-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4 | 16384 | 2269.79 | 3160.14 | 2954.25 | 0.768 | 0.935 |
| 定长 | 4 | 131072 | 19243.16 | 25706.20 | 24939.24 | 0.772 | 0.970 |
| 定长 | 8 | 16384 | 2941.03 | 3189.64 | 3082.88 | 0.954 | 0.967 |
| 定长 | 8 | 131072 | 23461.20 | 25800.95 | 25066.25 | 0.936 | 0.972 |
| 三段变长 | 4 | 16384 | 1911.24 | 2035.25 | 1882.27 | 1.015 | 0.925 |
| 三段变长 | 4 | 131072 | 16254.80 | 16605.97 | 15660.18 | 1.038 | 0.943 |
| 三段变长 | 8 | 16384 | 2714.49 | 2858.28 | 2736.77 | 0.992 | 0.957 |
| 三段变长 | 8 | 131072 | 21908.80 | 22553.44 | 21978.22 | 0.997 | 0.974 |

factor-ready 改协议在八项中较 FREE-only 快约 2.6–7.5%；H4 两项变长达到阶段 1×，H8 两项变长接近但尚未严格追平。八项均远低于最终 `C64/C32≥1.8`。该单变量有正收益，可保留为实验 checkpoint；不能把另一窗口 Delta-ready 的收益直接相乘。原始 CSV 和日志在 A2 私有 `msprof-factorepoch-a2-card5-dense/`、`msprof-factorepoch-a2-card4-varlen/`；本地 summary 是 `outputs/chunk-kda-c32-design/factorepoch-{dense,varlen}-summary.json`，含每次 Task、Block Num 和 CSV 路径。
