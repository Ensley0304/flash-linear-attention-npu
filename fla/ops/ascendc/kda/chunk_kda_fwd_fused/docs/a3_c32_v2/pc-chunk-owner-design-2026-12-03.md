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

上面的旧诊断输出损坏原因**已知**：`KDA_PC_TRACE` 在每个 task 正常输出完成后，故意用前六个输出 token 行承载计数，不是已观察到生产版越界或精度错误。但它无法同时证明同一次被插桩运行的完整输出正确，且每 chunk 都读取时钟；因此 `279/293 tick` 与分段比例只当方向性观测，不当新排布真实关键路径或 2P 决策的硬下界。

### 独立 GM 尾区稀疏诊断

为核对 StateReady，又编译了私有 `KDA_PC_STATE_TRACE`：只在每个 task 的 chunk `128/512/1024/2048`（存在时）采样，不写原输出的任何逻辑元素，不增加 kernel/launch，也不占用新的组内 flag。私有 stable wrapper 为输出底层 storage 每 `(seq,head)` 多分配 `1536 B`，仍给 ACL 描述符与调用者 `T` 行逻辑视图；trace 从逻辑输出 `T×H×V×2 B` 后开始，每 task 四样本×每样本 AIC/两 AIV 各128 B，且实际追加的整行数向上取整。`tests/diag_chunk_kda_pc_state_tail.py` 校验每个已写 record 的 magic、task、head、lane、chunk 和 tail 容量。此 wrapper 仅存在 A2 私有诊断 wheel，公开接口/生产 wheel 不含扩容。纯诊断 wheel SHA256 `f1552493...` 在 H4/T128K 定长、H8/T128K 三段变长与生产 wheel `f975e2b6...` 对同 seed `20261201` 输出均**逐位相等**，两个 case `mismatch_count=0`，非有限值为零。原始日志本地 `outputs/chunk-kda-c32-design/chunkowner-state-tail-{h4t128-dense,h8t128-varlen}.log`，远端同名。

| 稀疏样本，中位 tick | H4 定长，16样本 | H8 三段，56样本 |
| --- | ---: | ---: |
| AIC `StateReady` 等待 | 78 | 86 |
| AIV 等 `Delta` 完整通知 | 104 | 109 |
| AIV `UpdateState64`（含其内部 MTE2/V 等待） | 14 | 18 |
| AIV state `DataCopy` 发起到 `MTE3_V` 返回 | 0–1 | 0–1 |
| AIV `CrossCoreSetFlag<PIPE_MTE3>` 调用 | 0–1 | 0–1 |

调用立即返回不能证明 state GM 写完成，`CrossCoreSetFlag` 在目标 CANN 9.2.0 展开为 `ffts_cross_core_sync(pipe,...)`，而 AIC 等待为 `wait_flag_dev(flagId)`。作为定位 A/B，在**同样四个稀疏点**于 state `DataCopy` 后复用已有 `MTE3_S` ID0 明确等写回完成，再发布原 StateReady；无额外 event ID，不改变其他 chunk。这个诊断 wheel SHA256 `5d42293f...` 在同两项与生产轮逐位相等。H4 的 AIV store 段中位从 `0–1` 变 `35 tick`、AIC 等待仍 `77`；H8 从 `0–1` 变 `38 tick`、AIC 等待仍 `86`。单独 `PipeBarrier<PIPE_MTE3>` A/B 未使 store 段或 AIC 等待变化。证据说明每 lane 的 16 KiB state GM 写回约35–38 tick 在原协议下被异步排到通知后，定向完成等待只移动这段时间，**没有**缩短递推等待；剩余部分还含两个 AIV 的完成汇合、硬件组内 flag 可见性及各管线排队，尚不能各自量化。跨 AIC/AIV 的绝对 `GetSystemCycle` 差未证全核时钟同相，不用来推断固定 flag 延迟。原始 drain 日志本地 `outputs/chunk-kda-c32-design/chunkowner-state-eventdrain-tail-{h4t128-dense,h8t128-varlen}.log`；阶段性结论是不要把 StateReady 等待当作可直接删除的同步开销，继续寻找 state 传输与 consumer S3/S5 的重叠或降低实际搬运量。
