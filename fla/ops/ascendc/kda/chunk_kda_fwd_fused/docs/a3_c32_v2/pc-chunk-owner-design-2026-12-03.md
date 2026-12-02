# P/C producer 双 AIV 相邻 chunk owner 实验

基线是已八项验证的 [FREE/factor/solve epoch P/C](pc-solveepoch-a2-measurement-2026-12-03.md)。新路由仅在同时设置 `KDA_A3_C32_PC_EXPERIMENT=1` 与 `KDA_A3_C32_PC_CHUNK_OWNER=1` 时启用；仍为同一 MIX kernel、一次 launch、相同 resident pair 和四槽 ring。consumer 的 S3–S8b、GM record 字段与 C64/CP 回退不变。旧 P/C 路由可用第一个开关独立复测。

## 工作与驻留假设

旧 producer 两条 AIV **每个 chunk** 都计算完整 4096 元素 gate/31 行 prefix，各自只写 16 行的六类 factor，并且每 lane 做四个 2048 元素的 factor Exp。A5 的两个 subid 分别准备相邻 chunk，而非对同 chunk 做半行。新方案令 lane `j&1` 独占 chunk `j` 的完整 S0 与 S2：它只算一次完整 gate/prefix，然后依次调用现有 16 行因子函数处理 row0–15、row16–31；前半不发布 score，后半 score GM 写完后发布本 lane `VecReady0(j)`，最后两半 projection factor 与全部 32 beta/128 gamma metadata 完成 GM store 后，向两 consumer lane 的 factor epoch 分别发布相同代际。另一 producer AIV 对 `j` 提前发一个不承载数据的组内 `VecReady0(j)` 计数，然后准备 `j+1` 的完整 S0。AIC 仍对 `j` 等两个组内计数，所以只有真正 owner 完成 score 写后才能做 S1。S1(j+1) 可与 owner S2(j) 重叠；两条 AIV 都按 chunk 序号消耗 `CubeReady0`，避免旧 flag 计数滞留。

两条 AIV 的本地 `VecReady0` 计数序列完全相同：lane0 为 `real(0), no-op(1), real(2), no-op(3)...`，lane1 为 `no-op(0), real(1), no-op(2), real(3)...`。每 lane 在下一次自身 S0 前等待上一自身 S2 完成；不在 S2 仍读 beta 时覆盖同一 UB metadata bank。flag ID 仍按每 15 次握手轮换，consumer 的 factor epoch 每槽单写者由 chunk parity 对应 owner 固定决定。FREE 与 solve epoch 仍是原协议：owner 准备旧 slot 之前等自己 lane 的 FREE；S2 完成 M/A GM 写与 `MTE3_S` 后发布自己 solve epoch。

新方案没有增加 UB：每个 producer lane 只使用现有 16 行 qNorm/kNorm/factor、16 KiB gate/prefix 与临时区，依次处理两半而不同时驻留两份 factor。L1/L0 与 GM record 四槽不变。每 chunk gate Exp 工作由两份4096降为一份4096；四类 factor Exp 总元素仍为16384，因为每 chunk 两半都必须计算。代价是一个 owner lane 的两半因子串行，可能让 S0(j) 延迟翻倍；两 lane 处理相邻 chunk 可提高稳态吞吐，但不保证首块延迟或整算子收益。`PcPrepareOwnedFactors` 每次多写两个 128B 段首的标量 epoch，仍小于旧两个 AIV 的同槽 data DMA 总量。先以八项 FP64、实际 block 数和完整 Task Duration 验证，而不是用 S0 work count 推断加速。

关键风险：组内 `CrossCoreSetFlag<0x2>` 的 no-op 先于另一 lane 的真实 score 写，AIC 必须等待两 lane 的同 ordinal 计数；`CubeReady0` 每 lane 每 chunk 仍消费一次。若编译或 NPU smoke 不成立，先核对模式2事件计数和 flag generation，不能跳过一次 wait 或强迫全组 barrier。三段变长 `flagChunkBase` 保持原单调序号，task 边界仍用现有 done IB。该实验不改 partial state，不加 launch，不硬编码输入数据。

## A2 八项实测

私有 Ascend910B3/CANN 9.2.0 以 `-j16` 编译 fused 目标与 wheel；独立 venv、嵌入 OPP，wheel SHA256 `f975e2b6be8ed0322c1c72fe80ab2a949b2688ee144504566f89f55ee2c331d6`。八项 `check_chunk_kda_fwd_c32_a3_fp64.py` 直接 FP64 参考全部通过，非有限值均为零，归一化 RMSE 依次为定长 `0.004135899/0.004228325/0.004208981/0.004140406`、三段变长 `0.004135499/0.004228193/0.004208493/0.004140381`，与 solve-epoch 基线逐项相同。变长 `cu_seqlens=[0,T/8,3T/8,T]`。

`msprof --task-time=l0` 对完整调用预热1次、采样2次，取 `Task Duration(us)` 中位数；定长与 solve-epoch 版均在此 A2 card5，变长均在 card4。C64 V2 同 wheel、同 seed/input、同 card 的 Prepare+FwdH+Finalize 三个 task 求和；候选各项均为一个 `ChunkKdaFwdFused` task，定长 H4/H8 `Block Num=8/16`，变长 `16/20`。采样前后检查目标 card 无其他 NPU 进程。`旧 P/C` 列来自同卡 solve-epoch 八项历史采样，和本次 C64 略有波动，仅用于参考；本次候选/C64 是当前配对。

| 路径 | H | T | C64 µs | 旧 P/C µs | chunk-owner µs | C64/新候选 | 新/旧 P/C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4 | 16384 | 2254.18 | 2903.43 | 2870.68 | 0.785 | 0.989 |
| 定长 | 4 | 131072 | 19094.10 | 24508.78 | 22934.71 | 0.833 | 0.936 |
| 定长 | 8 | 16384 | 2908.40 | 3034.05 | 2892.22 | 1.006 | 0.953 |
| 定长 | 8 | 131072 | 23481.86 | 24530.99 | 23267.84 | 1.009 | 0.949 |
| 三段变长 | 4 | 16384 | 1919.26 | 1853.68 | 1864.52 | 1.029 | 1.006 |
| 三段变长 | 4 | 131072 | 16334.99 | 15288.74 | 14903.70 | 1.096 | 0.975 |
| 三段变长 | 8 | 16384 | 2689.70 | 2644.45 | 2639.64 | 1.019 | 0.998 |
| 三段变长 | 8 | 131072 | 21754.47 | 21427.60 | 21145.10 | 1.029 | 0.987 |

该 owner 排布在定长长序列省约5–6%，变长收益约0–2.5%，H4/T16K 变长有约0.6%波动/退化。八项均未达到 `C64/C32≥1.8`，故保持实验开关，不提升为默认。原始 CSV 与逐次样本在私有服务器 `msprof-chunkowner-a2-card5-dense/`、`msprof-chunkowner-a2-card4-varlen/`，本地摘要 `outputs/chunk-kda-c32-design/chunkowner-{dense,varlen}-summary.json`。下一步应以新排布的 P/C service 与消费者递推关键链定位限制；仅省一份 gate/prefix 不能消除整体约2倍差距。

## 同排布诊断：两端都限制稳态

另用私有 `KDA_PC_TRACE` 包（wheel SHA256 `03d0e0bf1414d344874a722ac1ece71b007821f6018448504c41f1dcc629a3aa`）运行 H4/T128K 定长与 H8/T128K 三段变长；这是**覆盖前六行输出的诊断包**，不能作为精度或生产耗时。两项均读回全部 AIC/AIV magic、pair 与 task，无记录碰撞。源码和 binary staging 的 `pc.h` 均显式恢复生产版 SHA256 `4fc23f8b7c0c947372e80fb814d13dc1fac9a395ac4a75fbb8692be69e44039b`，诊断 wheel 留在隔离 venv。原始日志本地 `outputs/chunk-kda-c32-design/chunkowner-trace-h4t128-dense.log`、`chunkowner-trace-h8t128-varlen.log`；服务器私有目录保留同名文件。

H4 定长每 pair 稳态约 `279–281 tick/chunk`；H8 变长按最慢 pair 约 `299 tick/chunk`，全局加权约 `293 tick/chunk`。H4 producer 每 AIV 的 `lookahead` 约 `205–206` tick（含另计的 FREE 等待 `27` tick），隔 chunk S2 摊到每 chunk `62` tick；producer AIC 纯 S1 约 `46` tick、等 score 因子约 `232` tick。H8 对应 `lookahead≈219`、FREE 等待 `37`、S2 均摊 `62`、S1 `47`、等因子 `246`。这说明仅移走 producer 侧同步仍无法把其服务时间降至目标，但该插桩未拆开 score 与 projection 两半，也不能把等待全当作可节省时间。

Consumer H4 AIC 每 chunk 的 S3 `53.5`、S8a `17.0`、S5–S8b `77.0` tick；另有等 M/A `53.5`、等 state `76.0`。H8 变长对应 `54.0/17.0/77.9`，等 M/A `56.2`、等 state `85.5`。三段计算调用之和约 `148 tick`，已接近 H8/T128K 定长按本机 C64/1.8 换算的约 `160 tick/chunk` 预算，也高于 H4/T128K 约 `130 tick/chunk` 预算；这只是插桩版段耗时之和，**不能**称为生产下界，因为各段内还含搬运/等待且生产与插桩频率可能不同。Consumer AIV 的 D/Delta 等待均约 `100 tick`，S4 约 `35–36`，S7 更新约 `16–21`，仍受 AIC 和 producer 的相互依赖约束。故单纯增加 producer（H4 2P:1C）无法保证达到1.8×，需要同时减少 consumer 递推链或提高其重叠；H8 当前 16 group 若增至每 head 2P:1C 共24 group，又超过20 AIC常驻容量。
