# a16 quartet: M/A、state 因果采样与 S6→S8b L0 复用审查

## 样本及边界

生产基线为 `a16c8d70`，本次只在隔离 A2 Ascend910B3 / CANN 9.2.0
源码副本、私有 venv 与私有 OPP 加稀疏诊断。生产源码、公开路由、单 launch、
RunFixed/C64/CP 均未改。基线 wheel SHA256 为
`cdf3cc49558523f5e036d1cf17fc960fb440b39684c81fa30d6f9f950b735738`，
对应 fused `.o` 为 `f3fa7834...` / `04d7033b...`。隔离 no-drain 与
drain wheel 分别为 `9f59879b...`、`114ac09c...`；两者的输出均与该
基线同输入 checkpoint **逐位相同**，非有限值为零。采样是 H4/T131072
定长 quartet，chunk 128/512/1024/2048，4 head × 2 consumer value part，
共 32 条消费记录、16 条对应 producer 记录；原始 JSON 与生成脚本在
`outputs/chunk-kda-c32-design/pc-a16-causal-trace-20261203/`。

诊断在输出 tensor 的独立尾部存放每 task、每样本四条相隔 128B 的
AIC/producer AIV/consumer AIV0/AIV1 记录；Python 只返回原始 T 长度视图，
尾部未作为模型输出使用。`KDA_PC_STATE_TRACE_DRAIN` 仅在上述四个 chunk
增加 `MTE3_S` 等待，是因果 A/B，不是生产优化。以下均为各 lane **本地
耗时**的中位数，单位为 `GetSystemCycle` tick；跨核时钟原点未校准，
不能把两核的绝对时间戳相减，也不能把各项 elapsed 相加成忙碌下界。

| 本地阶段 | no-drain | sparse drain | 解释 |
| --- | ---: | ---: | --- |
| producer owner：score 读入至 S2 返回 | 87 | 87 | 含 score DMA 与求逆，非纯向量忙碌 |
| producer：S2 返回至 M/A `MTE3_S` 完成 | 32 | 32 | M/A 真实 GM 写回完成链 |
| producer：epoch 写入至 DSB 完成 | 4 | 约 5 | 标量发布成本小于整段 S2/M/A |
| consumer owner：solve epoch 轮询 | 约 5 | 约 5 | S4 后才轮询；不能把 AIC 全部等待归为 producer 求逆 |
| consumer AIC：`VecReady1` M/A+Ccorr 等待 | 47 | 50 | 同时等两 AIV 的 S4 完成和 owner 的 solve epoch |
| consumer AIV：`UpdateState64` | 10 | 11 | BF16 state 更新局部阶段 |
| consumer AIV：state `DataCopy` 后现有 `MTE3_V` 等待 | 1 | — | `MTE3_V` 返回不证明 GM store 完成 |
| consumer AIV：state 写回含额外 `MTE3_S` | — | 21 | 稀疏 drain 揭示真实写回约 20 tick，可能有插桩扰动 |
| consumer AIC：两 lane `StateReady` 等待 | 48.5 | 49 | 包含慢 lane、通知可见性与 AIC 到达时序，不能全归 state DMA |

原 `KDA_PC_TRACE_SAFE` 的同版 H4 quartet 诊断已把 consumer AIV S4
列为约 21 tick/chunk，AIC S3/S8a 为 34/13、S5/S6 为 21/24、S8b
为 16、state 等待为 53。该轮采样与这里的稀疏诊断输出均逐位过
checkpoint，但插桩不同；只用它佐证 S4 是 `VecReady1` 的真实前置工作，
不把两轮时长逐项合计。producer owner 在 S2 后完成 M/A store 才发布
solve epoch；consumer owner 在 S4 写完 Ccorr 后才检查 epoch；两 AIV
各发 `VecReady1` 后 AIC 才继续。因此 M/A 等待是 **S4 与 S2 两条链的
汇合**。owner 的 solve 轮询约 5 tick，排除了「AIC 47 tick 全是 S2
尚未结束」这一解释，但没有跨核同步时间校准，无法再精确拆开 47 tick。

state 链是 `S6 Delta 完成 → 两 AIV 更新 BF16 state → MTE3 GM store →
两次 StateReady → AIC 下 chunk S3 读完整 state`。生产 `MTE3_V` 等待
本地近零不表示 GM 已落地；`CrossCoreSetFlag<...,PIPE_MTE3>` 将通知排在
MTE3 后面。稀疏 `MTE3_S` 表明写回是约 20 tick 的实际工作。加 drain
后 AIC 的状态等待未变短，说明这 20 tick 不能直接视为可消除的
等待，也不能把其余约 29 tick 简单归为通知；两 lane 到达及后续
consumer AIC 的自身工作会改变等待的重叠。

为避免把另一轮 stage 计时混作本轮因果值，第三个隔离 wheel
`5d90e2ad...` 只把 AIV 记录的两个闲置字段改为 D flag 等待起止，
其余数学、同步与 no-drain 版本一致。它同样逐位匹配 a16 checkpoint。
从四个采样 chunk 的稳态记录看，AIV 在 V 预取后等 D 的本地中位数
为 **61 tick**，D 到达后至 Ccorr `MTE3_S` 完成为 **20 tick**，随后
owner 等 solve epoch 为 **5 tick**；AIC 的 `VecReady1` 等待仍为
**47 tick**。D 等待发生在 AIC 等旧 state、做 S3 的期间，不能
把 AIV 的 61 tick 再加到 AIC 的 47 tick 上。`VecReady1` 还需两条
AIV 均完成 S4，且 producer owner 的 epoch 先发布；本地持续时间
证明了 S4 有实质工作，无法用当前未校准的跨核绝对时间判定 AIC
47 tick 中精确多少来自慢 lane 的 S4、多少来自通知或到达时序。

直接跳过 Delta GM 交接的 API 路线也已核实：目标 A2 CANN 9.2.0
和 A3 CANN 9.3.0.P009 的 DAV2201
`asc/impl/basic_api/dav_c220/kernel_operator_fixpipe_v2_impl.h`
均将 `FixpipeL0C2UBImpl` 标为不支持。`FixpipeL0C2L1Impl` 的
目的位置是 AIC L1，且类型检查只支持 FP32→INT8/UINT8/FP16/BF16，
不支持 S7 所需的 FP32→FP32；AIV 也不能把 AIC 私有 L1 当作
共享 UB 读取。当前 `Delta` 保持 FP32 精度并交给 AIV 更新 state 的
前提下，不得照搬 A5 的 L0C→UB 用法声称可以免除 GM 往返。

## S6→S8b L0 设计审查

当前 `pc.h` 的 L0A 仅 8 KiB、L0B 32 KiB，S3/S8a/S5/S6/S8b
都传同一 `aa/bb` 首地址，故 L0 **不是** ping-pong。GM 四槽、UB
state 双 bank、L1 因子双 bank 不能代替 L0 的别名证明。S6 的
`ComputeDelta32` 与 S8b 的 `AccumulateOutput32` 对 Y 使用完全相同
`LoadDataWithTranspose` 映射：L0B 目的为
`kBand*Columns*16 + colBand*256`，L1 源为
`colBand*Chunk*16 + kBand*256`。Y 在两者之间不改，且中间没有
另一 L0B 写者，故可让 S6 装入的 Y 一直保留至 S8b 最后 MMAD 读完，
省一次 4 KiB（quartet V64）或 8 KiB（V128）的 L1→L0B 装载。
这与已经否决的 S3/S8a **state** L0B 复用不是同一数据寿命。

若要让 S6 的 Delta Fixpipe 与 S8b MMAD 真正重叠，当前 L0A
首地址复用不可行：S6 Kres 为 128×32 BF16，即 8 KiB；S8b A 为
32×32 BF16，即 2 KiB。需把 A 放在 Kres 后的独立、合法对齐区域，
L0A 初始化至少 10 KiB，并核验 DAV2201 的实际 L0A 配额。
L0C 中 E0/E1 位于 0/16 KiB，短结果在 32/48 KiB，Delta 在
64–128 KiB，E 与 Delta 不别名。若新设计让两段 MMAD 重叠，
必须分别用真实的 M→MTE1 完成事件证明 S6 最后一次读 Kres 和
S8b 最后一次读 A 后，才释放各自 L0A 区；Delta `FIX_M` 真正完成后才可发布供 S7 的
`CubeReady2`，S8b 的 E Fixpipe 完成后才能复用 E 槽或结束输出。
需要单独确认 M/FIX 队列允许提前发 S8b 的 MMAD，不因现有
`FIX_M`、`M_FIX` 与 helper 末尾 `PIPE_ALL` 再次串行；不能仅删
barrier，也不能重试此前 S5→S6 Kres 预装导致 8,386,264 处差异的
旧布局。

这个候选的收益上界很小：同版有效阶段诊断中 consumer 整 chunk
约 227.6 tick，quartet producer 每两 chunk 约 454 tick，双方
服务周期接近；**整个** S8b elapsed 仅 15.95 tick（约 7.0%）。
即使不现实地消掉 S8b 全部 elapsed，也远不足以把当前约 1.0–1.2×
提升至目标 1.8×；Y 重载和可重叠 Fixpipe 只是其中一部分，实际
上界更低。因此本轮不把 L0 复用/扩槽作为下一主优化变量，不改
生产 kernel。下一结构候选需同时缩短 consumer 的 state 递推交接
和 M/A+Ccorr 汇合，或减少它们背后的实质工作；先用本因果图做
容量与数值边界设计，再选可验的完整候选。旧分半 D/Delta Fixpipe
以及单纯改通知时点已分别实测回退/无稳定收益，不再重复。

本诊断没有重测八项完整性能，也没有把采样 wheel 当成达标版本。
生产八项单 kernel、Python FP64 与原 C64 完整调用对比仍以
`a16c8d70` 的既有验收为准，八项尚未达到 1.8×。
