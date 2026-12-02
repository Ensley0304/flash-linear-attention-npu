# P/C producer 预制 W/U 的关键链评估

基线 `2f2c2e27` 的 H4/T16K 定长 A2 同卡严格采样：1P 预取 C32 `2854.09 µs`、完整 C64 `2236.61 µs`，每 head 512 个 C32 chunk。达到 1.8× 时 C32 总耗时须≤`1242.56 µs`，按稳态粗算须从约`5.57`降到`2.43 µs/chunk`，差约`3.15 µs/chunk`。这些是整算子耗时除 chunk 数，不是 stage 纯 busy 时间或理论下界。

## 当前源码的精度与数据流

`chunk_kda_fwd_32_pc.h` 中 producer 完成 S0/S1/单owner S2 后写 M/A；consumer S3 用 `Kplus@H` 生成 FP32 D 的16 KiB GM记录，S8a 用 `Qplus@H` 将 E 留在 L0C。两个 consumer AIV 的 `CorrectValues16` 从 BF16 V 与 FP32 D 做逐元素 `β·(V-D)`，**在 Ccorr 写 GM 前舍入到 BF16**。AIC 的 `ComputeY32` 再做 BF16 M × BF16 Ccorr，**Y 舍入 BF16 并留 L1**，随后 S6 的 FP32 Delta、S8b 的 E+A@Y 和 S7 的 BF16 state 更新沿用既定边界。beta 是 S0 元数据 FP32；Kplus、M、V 和 H 在相关矩阵乘前为 BF16。

实数域可写 `Y=M[β⊙(V-Kplus·H)]=U-W·H`，其中 `U=M(β⊙V)`、`W=M(β⊙Kplus)`。实际 kernel 的 `round_bf16(β⊙(V-D))` 位于 M 乘之前，分配律不能穿过这个舍入；U/W 的生产位置、β输入 cast 以及 U/W 输出 cast 都会形成新 BF16 边界。因此不能沿用逐位 checkpoint 判等，若实施必须直接跑八项 FP64 原阈值。

## 两种实现的不可隐藏交接

当前每 chunk Cube 工作（2MNK FLOP）为 S1 `0.524M`、S3 `1.049M`、S5 `0.262M`、S6 `1.049M`、S8a `1.049M`、S8b `0.262M`，合计`4.194M`。全 W/U 方案让 producer 在 S2 后多做两次 `32×32 @ 32×128`，即`0.524M` FLOP；consumer 用同样大小的 `W@H` 替换 S3，只去掉`0.262M` 的 S5 MMAD。当前 S3 可在 S2 并行时启动；新 W 必须在 S2 和 producer W MMAD 后才就绪，因此 S3 等价计算被移动到更晚的依赖链。

更重要的是，当前 S5 直接将 Y 写 L1。现有代码和已验证 API 使用方式没有将 producer 给的任意32×128 U 预装为 FP32 L0C 累加初值的路径；这不是断言硬件绝无此能力。按本 kernel 已验证的 Fixpipe/向量接口，全 W/U 的直接实现链需：AIC `W@H`→FP32 Z 写 GM→AIV 读取 Z 与 U、相减并舍入 BF16 Y→Y 写 GM→AIC 将 Y 装 L1→S6/S8b。该 AIC→AIV→AIC 往返**发生在 Y 的串行关键链上**；旧 S4 的 D→AIV→Ccorr 交接则可与 S8a 重叠。即使 producer 的两个额外 GEMM 完全藏在空闲算力里，新链仍新增一次 GM Y 写/读及完成事件，且 W 在 S2 后才可用。

以每个32×128 BF16矩阵8 KiB、FP32矩阵16 KiB计，直接 GM 路径的阶段性传输预算如下；只计两方案不同的 S3/S4/S5 与 U/W 准备，不把共有的 state、P、A 或 Delta 搬运重复计入：

| 路径 | 独有传输 | KiB/chunk |
| --- | --- | ---: |
| 原 S3/S4/S5 | D 写/读、V 读、Ccorr 写/读 | 16+16+8+8+8=56 |
| U/W producer | 原 V 读，βV、βK 的 BF16输入写/读，U/W 写入record | 8+8+8+8+8+8+8=56 |
| U/W consumer | U/W 读，Z 写/读，Y 写/读 | 8+8+16+16+8+8=64 |

U/W 直接路径合计约120 KiB/chunk，比原路径增加64 KiB/chunk。Kplus 因子从record读出的8 KiB没有列入两边：原方案由 consumer 读取，新方案改由 producer 读取，总量不变。这个预算假设 β 缩放结果经 GM 交给 producer AIC、U/W 保存在当前四槽 record 的新字段；若以合法 UB→L1 接力，可减少中间16 KiB写读，却不能自然消去 consumer 的 Z/Y 往返。每槽至少须增加 U/W 两个8 KiB字段，四槽合计64 KiB/head，并逐字段等待最后读者后才能复用；现 `RecordBytes=180 KiB` 没有这两个空槽。producer 的 L1 现用200 KiB/512 KiB，L0C128 KiB/128 KiB，AIV UB180 KiB/192 KiB：不能凭 L1 余量断言可把两矩阵塞入 L0C 或 UB，尤其 E16×2、短结果16×2、Delta64 已占满 L0C。

“只预制 W”的替代可在 consumer AIC 先算 `(-W)@H` 再以 `M@(β⊙V)` 原位累加，Y仍由 Fixpipe 直接留 L1；它避免 Z/Y 往返，却**不减少 consumer 的 S3+S5 Cube FLOP**（只是把 S3 换成同规格 W@H），producer还多一遍 `0.262M` FLOP 的 W GEMM与缩放输入交接。它只可能缩短 S4 的向量/GM等待，并使原本与 S2 重叠的 S3 改为等待 producer 的 W；故不是足以填补约3.15 µs/chunk缺口的优先结构候选。这个判断不是用总 MAC 单独推断，而是同时基于已验证的 Y 驻留、S3||S2 依赖、S4||S8a 重叠和新增串行交接。尚无可直接证明正收益的生产 stage 纯 busy trace，不能把旧破坏输出 trace 的 tick 当定量下界。

## 决策

暂不把全 W/U 变换写入单融合热路径：它把早期 S3 移到 S2 后，增加 producer 两个短 GEMM，并使 Y 从原本 L1 驻留变成至少一次额外的 AIC→AIV→AIC GM往返；当前已验证 API/layout 下，没有同时缩短消费者关键链和保持BF16边界的高收益实施。2P:1C 同卡实测的 H4 定长还显示 producer 数量翻倍仅带来约0%变化，但这只说明单纯增加供给无效，不能当作 producer 空闲时长的精确值。若未来证实可用公共 API 在 AIC L0C 低成本装载任意 U 或可融合 U−W·H 的合法 epilogue，应重新建模，再以独立 opt-in 跑原阈值直接 FP64，而不是把本静态评估当成数值否决。当前优先保留已验证1P预取和独立V64 consumer分片实验的边界。
