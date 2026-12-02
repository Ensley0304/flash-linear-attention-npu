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

## 第二版候选：完整下一 chunk score 生产与双 AIV S2

A2 第一版的六项收益约 10–12%，H8 三段变长回退，说明半块 S0 隐藏不足。下一轮只改 producer 的跨 chunk 调度，不改 consumer 算术、GM record 布局或变长任务映射。每条 producer AIV 在准备本 chunk 自己的 16 行后，**均**预取下一 chunk 自己的 16 行；这使下一 chunk 的 32 行 score 因子可以在当前 owner S2 前全部写入，而非仅非 owner 的 16 行。每 lane 在下一 chunk 跳过已完成的 S0/metadata/credit，不重复发布 factor IB 信号。`PrepareGatePrefix32(j+1)` 使用另一个 metadata bank，之后 `PrepareFactors32` 原有数值顺序、BF16 cast 和 GM 写回不变；下一次循环的 `PrepareGatePrefix32(j+2)` 才回到当前 bank，此时本 lane 的 S2(j) 已结束，或本 lane 在 j 本来就是非 owner。

producer AIC 的 `VecReady1(j)` 只用于旧调度中等待 S2 后才进入 S1(j+1)，**不是** Score(j) GM 的最后读保护：Score(j)、M/A(j) 和因子(j) 属于不同 ring slot，slot j 的下一代写入仍受 consumer 返回的 `FREE(j)` 约束。第二版删除这一 producer 侧 AIV→AIC stage1 通知及对应等待，只保留每 lane 每 chunk 恰好一次 `VecReady0(j)`。早到的 `VecReady0(j+1)` 使用原先已为 j 轮消费的计数方向；同一物理 flag 每五个 chunk 轮换，四槽 credit 限制生产者超前，低于 15 次计数上限。producer AIC 仍按 chunk 顺序等待两 lane 的 `VecReady0(j)`、运行 S1、Fixpipe 写 Score(j)、发布 `CubeReady0(j)`；各 lane 按自己的顺序等待 `CubeReady0(j)`，owner 才完整读取 Score(j) 并运行 S2，向对应 consumer owner 发布原有 solve IB 信号。这样 AIC S1(j+1) 可在 owner AIV S2(j) 期间运行，另一 AIV 可成为 j+1 的 owner 并在收到 `CubeReady0(j+1)` 后求逆；两次 S2 仅在不同 AIV 物理 UB 和不同 GM slot 中重叠。实际重叠量必须由新 trace 证明，不能从依赖图直接推导性能收益。

| 对象/事件 | 第二版写入或发布 | 消费与释放条件 |
| --- | --- | --- |
| S0(j+1) score 因子 | 两条 AIV 各写 16 行 GM 后各发布一次 `VecReady0(j+1)`；projection 与 metadata 随后完成并各发一次 factor IB | AIC 两 lane ready 后读 score 因子；consumer 各 lane factor IB 后读 projection/metadata；slot 重用仍等各自 FREE |
| Score(j) | producer AIC S1(j) 的 Fixpipe 完整写回后发 `CubeReady0(j)` | owner AIV 收到后 GM→UB 整块读取并完成 S2；四槽 FREE 比该最后读更晚 |
| M/A(j) | owner AIV 完成 S2 和 GM DMA 后发 solve IB | consumer S5/S8b 读完；FREE(j) 在 consumer j+1 后返回 |
| producer `VecReady1(j)` | 删除，AIC 不再以 S2 完成为 S1(j+1) 前置条件 | 不涉及数据最后消费者；省去该 stage 的 CrossCore 计数 |
| UB metadata/Work | 当前 j 和下一 j+1 用相反 bank；S0(j+1) 与 S2(j) **在同 lane 顺序执行** | 不新增 UB；仍为 180 KiB/AIV。S2(j) 只需当前 beta bank，Work 可在 S0(j+1) 完成后复用 |

四个 GM record 仍按 slot 独立，`FREE(nextSlot)` 必须在该 lane 预取前消费一次；consumer 只在当前 chunk+1 完成后返还上一 slot，不因 producer 无 state 而提前放行。跨三段 task 的 done/initial state 协议不变，不预取下一 task。需要先完成全八项 Python FP64/单 launch，再同机同输入 C64、固定稳定 C32、第二版 P/C 各两次以上 Task Duration；若 flag 复用触发等待错误或输出差异，本实验不得提升默认路由。

第二版的八项 A2 私有 DEV 路由实测已完成：精度和单 launch 通过，性能仍未追平 C64，H8 三段变长仍回退。源哈希、wheel、逐项数值与 CSV 路径见 [pc-fullscore-a2-measurement-2026-12-02.md](pc-fullscore-a2-measurement-2026-12-02.md)。

## 第三轮单变量：S2 pivot 直接读

从独立单组路线 `04c82b44` 只取 `chunk_kda_fwd_32_inverse.h` 的核心变更：`InvertUnitLower32` 不再每步复制 pivot 行到 `rowCopy`，而让 `MulAddDst` 直接读 `inverse[k*32 : (k+1)*32]`。目的地址从 `inverse[(k+1)*32]` 开始，源行与所有本步写行物理不重叠；本步后的 `PipeBarrier<PIPE_V>()` 继续保证下一轮 pivot 行的真实 RAW 依赖。调用方在预先广播系数后的屏障、Score GM→UB、M/A 写回和 solve IB 顺序均不变。P/C owner 是 `lane==bank`，相邻 chunk 由不同物理 AIV 执行，各自持有独立 180 KiB UB；直接读只访问本 lane 的 `inverse`，不会跨 owner 共享地址。旧 `rowCopy` 参数和原 scratch 地址暂保留，避免把 UB 布局重排叠加进本轮。按同一八项先 FP64 精度，再完整三方 msprof，不能把单组 5–6% 收益直接外推给 P/C。

八项 A2 私有 DEV 路由已经完成，精度逐项不变、单 kernel/launch 成立；P/C 的 pivot 净收益仅约 `-0.6%` 至 `3.9%`，八项仍全慢于 C64。固定稳定 wheel 与新 wheel 的单组+pivot 路由已分开测量，完整口径和原始数据见 [pc-direct-pivot-a2-measurement-2026-12-03.md](pc-direct-pivot-a2-measurement-2026-12-03.md)。
