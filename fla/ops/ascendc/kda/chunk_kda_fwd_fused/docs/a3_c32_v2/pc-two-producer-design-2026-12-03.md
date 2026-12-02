# H4 定长 2P:1C 常驻 group 实验

基线 `a3cfff1a` / `71e3a9bc` 在 H4 定长仍只有 C64 的约 0.82–0.86 倍。前次 consumer 侧 S2 迁移使八项回退 5.9–10.0%，故本轮只改变 **producer 数量/任务条带**。私有 `KDA_A3_C32_PC_TWO_PRODUCERS=1` 仅在 PC、chunk-owner、factor-prefetch 均开启且 B1/H4/定长固定 case 时有效。每 head 三个常驻 MIX group：P0 准备偶数 chunk，P1 准备奇数 chunk，C 顺序消费全部 chunk；共 12 AIC+24 AIV，小于 A2/A3 的 20 AIC+40 AIV。H8 和三段变长继续原 1P:1C。每次仍一个融合 kernel/launch，公开路由、CP/C64 回退不变。

## 依赖和代际

每 head 沿用四个 180 KiB record 和四个 1 KiB metadata，slot=chunk%4。P0 仅写 slot0/2，P1 仅写 slot1/3，各自跨四 chunk 重用；C 的 state 链仍 j→j+1。每 producer 的双 AIV 以本地轮次 `chunk/2` 交替完整拥有一个 chunk，避免其中一 lane 永久闲置。producer 本地 AIC 的 S1(j+2) 可与其 AIV S2(j) 重叠；另一 producer 同时推进 j+1。C 的 S3/S4 只等对应 P 的 factor epoch，S5 等其 solve epoch，S7 等本地整 Delta；不让跨组 flag 提前代表未完成数据。

每 producer owner 在 metadata、六因子写完后，向本 group 两 lane 的 factor epoch（每 flag 独立128B）发布 `floor(chunk/4)+1`；S1 Fixpipe score 完成后本地 CubeReady0，owner 完整 S2/M/A 写完后发布 solve epoch。C lane 在 S4(j) 完成后对实际 producer 的 factor/solve owner索引等待，AIC 经 VecReady1 才读 M/A+Ccorr。C 在 S4(j) 后发布前一个 record 的 FREE：目标 producer 按 released chunk 奇偶定位，消费者两 lane 各自写目标 producer 同 lane 的 free epoch；producer 复用 `j+4` 前等待该代际。初始 FREE/ready 所有写者单 kernel 内完成，`SyncAll` 后才读；只用一个写者更新每个128B flag。现有本地 CrossCore mode2 限同一 group，不跨 P0/P1/C 使用。C 保持两个 BF16 state bank，P0/P1 不保有 state。L1/L0/UB 每 group 与现基线相同；GM 每 head 仍四 record，flag 数随 AIV 总数增加，host workspace 公式用12 blocks计算。

风险：P0/P1 是两个有等待的常驻 producer group，必须与四个 C group 同时驻留；只在 blockDim=12 且 runtime 核数充分时启用。producer 本地 `chunk/2` bank 与 record 的 `chunk&1` bank分离，不能让预取 j+2 覆盖当前 S2 metadata；C 保持全局 `chunk&1` 双缓冲。producer 跳过非本组 chunk 后本地 CrossCore counter 的 flag ID/计数仍要逐轮核实；跨 task重用本路径不支持。先 H4T16 死锁/精度，再 H4T128；随后八项 Python FP64 和完整同机 C64/固定稳定/1P预取对照。若 H4 定长未见显著提升，不推广到 H8 或变长。

## 首次路由失配

首次编包后，H4 定长 `msprof` 的 Block Num 仍为8，说明实际走了 1P:1C；当时八项 FP64 也只验证了旧调度，不能作为本实验精度证据。隔离诊断 wheel 在 host tiling 中停止实际 launch 并回报 `pc=1, owner=1, prefetch=1, varlen=1, heads=4, two=0`。公开 BSND“定长”调用在 wrapper 内仍传一段 `cu_seqlens=[0,T]`，因此 `isVarlen` 为真；正确区分是 `nSeq==1` 对比三段 `nSeq==3`。已将私有路由由 `!isVarlen` 修成 `nSeq==1`；诊断拒绝路径不进入正式代码。之前 Block Num=8 的 raw profiler 目录 `msprof-two-producer-a2-card5-dense` 和 `msprof-two-producer-explicit-opp-h4t16` 作废，不进入性能表。此后必须先观察 H4 定长 Block Num=12 再计精度/性能。

修正路由后的 `two-producer-v2` wheel 直接 FP64 H4T16 normalized RMSE=0.06793，未过原阈值。与预取基线逐位对照，首错是 token32、即 chunk1，chunk0 完全一致；前八 chunk 的误差从 chunk1 最大后持续衰减。源码核查发现 P1 的初次 `PcPrepareOwnedFactors` 仍使用 `firstToken`，本应是 `firstToken+chunk*Chunk`，导致 P1 把 chunk0 输入写到 chunk1 record。已修正并重新编包；v2 的精度结论作废，不进入性能表。该定位说明还需区分内核运行完成和数学输入绑定正确，不能仅用 `timeout`/无死锁验收。

## v3 八项验收与结论

v3 wheel SHA256 `e5f8d726a3e85ad99991f0604ecdcc1f58b1699dd5b1915da234ede01371cacb`，嵌入 A2 C32 `.o` 两份 SHA256 为 `7b7b6dc9a737c7fbb72ba90dddcc300a89b84db3a2d30c540d40c7bc8e76da86` 与 `0b34b5d978a417a5ea524ef444168555c879f9d60d7b5e0b64d4851a25583572`，host tiling `.so` 为 `46628f218f20854a59a7010db0490404988ed87000eadf62bc05a8e7f249d416`。A2 Ascend910B3/CANN9.2.0 私有 venv 和显式 wheel OPP。八项与先前直接 FP64 通过的预取 wheel `d00c182b...` 同输入逐位一致，mismatch count 全0、无非有限值；checkpoint 的 seed 和完整 `cu=[0,T/8,3T/8,T]` 已核对。实际 H4 定长 Block Num=12，其他定长16、三段变长16/20，C32 每调用一 kernel/launch。

卡0严格 `msprof --task-time=l0`，每路预热1、采样2，C64 的 Prepare+FwdH+Finalize 三任务逐次求和。每个 task 前后用 `npu-smi` 核查并写 UTC、PID、命令归属；48 个采样边界全部空闲、无未知或外部 PID。下表为此轮同卡同输入完整调用中位数，单位 µs：

|路径|H|T|C64|固定 RunFixed C32|本候选 C32|C64/候选|
|---|---:|---:|---:|---:|---:|---:|
|定长|4|16384|2236.61|3696.57|2858.54|0.782|
|定长|4|131072|18960.22|30305.09|23041.67|0.823|
|定长|8|16384|2935.01|3765.45|2892.64|1.015|
|定长|8|131072|23409.21|30401.05|23224.99|1.008|
|三段变长|4|16384|1909.94|2285.25|1796.32|1.063|
|三段变长|4|131072|16310.48|18842.71|14420.75|1.131|
|三段变长|8|16384|2714.04|2805.74|2552.04|1.063|
|三段变长|8|131072|22018.30|22675.75|20520.77|1.073|

另在同一卡0严格测原 1P 预取 wheel 的 H4 定长：T16K `2854.09`、T128K `22909.59` µs，四个边界检查全空闲。本 2P 分别 `2858.54` 和 `23041.67` µs，即比 1P 慢0.16%/0.58%，均处于小幅波动范围。卡3早先同卡 A/B 也分别显示 2P 慢约1.0%/2.3%。因此**不把 2P:1C 提升为默认**：增加 producer 数量没有改善 H4 定长递推，当前资源约束更可能在 consumer 侧；这不是 producer 纯 busy 时长的精确测量。八项全部低于 C64/C32≥1.8 目标。保留本实验代码的隔离 git checkpoint 和原始 CSV，随后恢复已验证的 `a3cfff1a` host/kernel。严格 summary 和占用日志在本地 `outputs/chunk-kda-c32-design/two-producer-v3-card0-eight-strict-{summary.json,occupancy.jsonl}`，同机 raw CSV 在私有 `msprof-two-producer-v3-card0-eight-strict/`；1P 对照 raw CSV 在 `msprof-prefetch-card0-h4dense-strict/`。首次卡3中途独占检查失败的三方批次以及 v1 Block Num=8、v2 错输入的批次均不作为验收结果。
