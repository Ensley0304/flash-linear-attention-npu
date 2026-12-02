# P/C producer 跨 chunk 依赖审查（实验设计）

本文只针对 `KDA_A3_C32_PC_EXPERIMENT=1`；默认 `RunFixed`、C64 V2 与 CP 路由不变。目标仍是固定八项 Python 精度、单 kernel/launch，以及同机完整前向相对 C64 V2 ≥1.8×。当前 balanced P/C 版八项三方数据已补齐且均未达到 1×，完整表、物理 Chip 与原始 CSV 见 [multi-group-feasibility-2026-12-02.md](multi-group-feasibility-2026-12-02.md)；不能提升实验路由。

物理8 完成的六项候选/C64 耗时比按 H4/T16K、H4/T128K、H8/T16K、H8/T128K 定长、H4/T16K、H4/T128K 变长顺序为 `1.498/1.527/1.230/1.243/1.098/1.104`；距 `1/1.8` 目标还需约 `2.70/2.75/2.21/2.24/1.98/1.99×` 候选自身加速。这是**整算子**缺口，不能用一次局部通知或半块预取的理论上限承诺达到。原始 CSV 在服务器 `msprof-pc-balanced-threeway-physical8-all8-guarded/` 和 `msprof-pc-balanced-threeway-physical8-h4t128varlen-retry/`，每 case C64 三 kernel、两条 C32 各一 kernel，预热1/采样2；前一目录在 H4/T128K 变长的稳定版后置设备检查遇到别人的进程并中止，该项只取后一目录的完整重测。

物理12 随后完成 H8 的两项三段变长。T16K 的 C64/稳定/P-C 为 `2911.312/3212.336/3331.103 us`，T128K 为 `22919.503/25633.949/26584.039 us`；P/C/C64 分别 `1.144/1.160`，P/C/稳定均约 `1.037`，三方单次分别 3/1/1 kernel。原始 CSV 在 `msprof-pc-balanced-threeway-physical12-h8t16varlen/` 与 `msprof-pc-balanced-threeway-physical12-h8t128varlen-retry/`。这两项 P/C 反而比稳定版慢；H8 三段任务映射的最大 pair 工作量为 7/8T，是需要单独处理的调度瓶颈，不能把 H4 变长收益外推到 H8。

## 当前每 chunk 的生产与消费

| 对象 | 写者 | 最后消费者 | 当前同步 |
| --- | --- | --- | --- |
| score 三因子 P，48 KiB/record 的前半 | producer 两条 AIV 各写 16 行 | producer AIC S1 的 GM→L1 | 两条 `VecReady0(j)` 后 S1 |
| projection 三因子 P，48 KiB/record 的后半 | producer 两条 AIV 各写 16 行 | consumer AIC S3/S8a/S6 的 GM→L1 | 每 lane 的 factor `IBSet`→consumer `IBWait`→`VecReady0(j)` |
| beta/gamma，1 KiB metadata/slot | producer 两条 AIV | consumer 两条 AIV；beta 还供 producer owner S2 | factor `IBSet`；跨 task 的 done flag 防复用 |
| Score，8 KiB/record | producer AIC S1 | producer owner AIV S2 | `CubeReady0(j)`；S2 读完后才可回收该槽 |
| M/A，4 KiB/record | producer owner AIV S2 | consumer AIC S5/S8b | solve `IBSet`→consumer owner `IBWait`→`VecReady1(j)` |
| Ccorr/D/Delta/State | consumer AIV/AIC | consumer 同一 pair | 独立于 producer 的 ring 字段；State 按整 Delta 交接 |

每 pair 有四份 `(180 KiB record + 1 KiB metadata)`，factor/solve/free 各四个 slot flag，另有跨 task done flag。`FREE(slot)` 必须在 producer 对相同 slot 的下一代写入前到达；factor、Score、M/A 的 GM 地址都随 slot 回绕，不能仅因 consumer 不写 Score 就提前无条件重用。变长 pair 的下一 task 还依赖 consumer 的 final StateReady 被 AIC 确认、两条 AIV 的 done 被 producer 收到，不能删去 task 边界确认。

Producer AIV UB 当前各 180 KiB：`StateUb[0,32 KiB)`、`VUb[32,40 KiB)` 在 producer 角色未使用；`MetadataUb[40,44 KiB)` 为两代；`WorkUb[44,180 KiB)` 中 S2 使用低约 64 KiB，预取 gate 位于高区。两条 AIV 是物理独立 UB，因而非 owner 在 owner 求逆时可处理下一代自身数据；但 producer AIC 的 S1(j+1) 必须等下一代 **全部 32 行** score 因子 ready，不能把非 owner 的 16 行 ready 误认为整个 S1 可启动。AIC 的 L1 两代合计 200 KiB，L0A 8 KiB/L0B 32 KiB 仍单槽；S1(j+1) 的 MMAD 不能与 S1(j) 同时执行，但可在 S1(j) 结束后与 AIV S2(j) 重叠。

## 下一轮单变量候选与验收

当前 producer AIC 在 S1(j) 后等 `VecReady1(j)`，producer 两条 AIV 在 S2(j) 结束后才共同进入 S0(j+1)。单独删 AIC wait 不会产生 S1/S2 重叠，因为 score 因子仍未齐。先针对 producer 做有界跨 chunk 流水：非 owner 在本 chunk 的 score/projection 及 metadata DMA 完成后，使用另一 metadata bank 准备下一 chunk 的自身 16 行；owner 继续 S2(j)，结束后补齐下一 chunk 的另一半。producer AIC 在 S1(j) 的 L0C/Fixpipe 最后消费者退休、下一 slot 有 credit 且两条 score-ready 到齐后，可执行 S1(j+1)；当前 Score(j) 保留在不同 ring slot，直到 S2(j) 完成 GM 读取。这一步预期只隐藏一部分 S0，不应宣称已实现 S1(j+1)∥S2(j)；若 producer service trace 显示收益不足，再评估非 owner 预备下一 chunk 全 32 行 **score-only**、owner S2(j) 同时执行的方案。后者必须单独设计 projection 因子的后续完成位置和 Q/K 归一化结果的驻留/重算代价，不能在现有 180 KiB UB 上口头假定有完整第二代。

实施前需诊断记录 producer 每 chunk 的 S0、S1、S2、`FREE` 等待与 consumer 的 factor/solve 等待及 S3–S8b service；诊断插桩若覆盖输出，只用于相对占比，不作为精度或性能验收。同步改动必须逐 lane 证明 `VecReady0/1` 与 `CubeReady0` 的轮次、slot 信用、异步 GM 最后读写和变长 task 边界。先 Python 八项输出与固定 checkpoint 对照，再以同机同输入 C64/稳定/P-C 完整 Task Duration 和 1/3/1 launch 数验收；任何受全卡并发影响的 profile 重测该 case 三方。

### 第一版实现边界

实验源码已让当前非 owner AIV 在 `CubeReady0(j)` 等待前，将 S0(j+1) 的自身 16 行写入下一 ring slot，并消耗该 lane 对应的 FREE credit；下一 chunk 成为 owner 时跳过重复 S0 和 credit wait。它保留原 `BuildScoreOperandsFirst16`/`BuildProjectionOperandsAfterScore16` 数值顺序，临时禁止在预取函数内部发布 `VecReady0(j+1)`，先等 `CubeReady0(j)`、发布 `VecReady1(j)`，再发布 `VecReady0(j+1)`；两次信号可能复用同一物理 flag，因此顺序不能颠倒。`factor IBSet` 在下一 slot 的 metadata 与全部六因子 DMA 完成后发布，跨 task 不预取。此候选只重叠一半 S0 和 owner S2，**不实现完整 S1(j+1)∥S2(j)**。私有 A2 910B3/CANN 9.2.0 仅 fused kernel 编译目标通过；未安装 A2 wheel、未运行 NPU 或精度/性能，且公开 `ascend910b` 注册未进入开发分支。A3 完整构建与八项门禁仍待执行。

上段记录的是实现当时的状态。后续已完成 A3 八项 Python checkpoint 等价检查，以及 A2 私有 DEV 路由八项 FP64 精度和同机三方完整性能，详情见 [pc-lookahead-a2-measurement-2026-12-02.md](pc-lookahead-a2-measurement-2026-12-02.md)。A2 八项均未追平 C64，不是 A3 性能验收。
