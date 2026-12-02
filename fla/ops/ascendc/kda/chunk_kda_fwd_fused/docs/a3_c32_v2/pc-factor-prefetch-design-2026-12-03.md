# P/C consumer 下一 chunk 因子 L1 预取实验

基线 `8309df02`/`53de0109`：相邻 chunk 由两条 producer AIV 各自拥有完整 S0/S2，consumer AIC 的当前 S8b 完成后等 StateReady，再进入下一轮读取 Qplus/Kplus/Kres 三份 32×128 BF16 factor。独立 GM 尾区稀疏诊断确认 H4/H8 长序列在这段 StateReady 等待中位约78/86 tick；定向完成事件证明其中约35–38 tick 与两条 AIV 的 state GM 写回有关。不能把全部等待视为可删除，因此本实验只尝试**重叠下一 chunk 的 L1 搬运**，不改变 state 更新或发布时点。

仅在 `KDA_A3_C32_PC_EXPERIMENT=1`、`KDA_A3_C32_PC_CHUNK_OWNER=1`、`KDA_A3_C32_PC_FACTOR_PREFETCH=1` 同时成立时启用。consumer AIC 在 S8b(j) 和 `CubeReady2(j)` 之后，直接等 producer owner 已发布的 `factor_epoch(j+1)`，将下轮 Qplus/Kplus/Kres 装入 L1；然后按原协议等 `StateReady(j)`。下一轮仍消费两个 consumer AIV 的 `VecReady0(j+1)` 计数，但跳过这三份已装载因子，照常从 GM 装载刚更新的 state 并运行 S3/S8a。chunk0 和每个新 sequence task 的首块照常装载，不从前一 task 继承 L1。producer/consumer 固定 pair、四槽、epoch 与 READY/FREE 代际、BF16 边界及 C64/CP 回退均不变。

别名与生命周期：S8b(j) 完成时，当前 factor 的最后消费者 S8a(j) 和 Delta(j) 已结束；`PFieldBytes/2` 以 BF16 元素计是 8 KiB，两 bank 的 Qplus/Kplus/Kres L1 区各自独立。A(j)/Y(j)/E(j) 的输出已完成；三份新 factor 的 L1 区与它们分离。producer 在写完 j+1 的六 factor 和 metadata、MTE3 完成后才发布该 slot 的 factor epoch，consumer AIC 等到相同代际才开始 GM→L1；该 slot 不会在后续 S4(j+2) 释放 FREE 前被 producer 重写。新 L1 DMA 仍由下一轮 S3 内已有 `MTE2_MTE1` 事件在 L1→L0 使用前排干；没有新增硬件 flag 或 launch。变量只在 consumer AIC 排序与跳过重复加载。

风险：factor epoch 若晚于 S7(j)，直接等待会拉长关键链；下一轮 `VecReady0` 仍因 AIV S7(j) 而晚到时，本实验只能减少搬运不能移走本地通知。按 `msprof` 同机八项精度、单任务数和完整 C64/固定稳定/前一 P/C 对照验收，未通过不提升默认。该预取不会单独解决1.8×的全部缺口。

## A2 八项验收

私有 A2 Ascend910B3/CANN 9.2.0 构建 `-j16`，独立 wheel/venv/OPP SHA256 `d00c182b314f264a74c30ed8f1218362e3242b5b5beef779aa3ed369111b9722`。wheel 内 host OPP 明确含 `KDA_A3_C32_PC_FACTOR_PREFETCH`，两份 fused `.o` SHA256 `d6077490.../58d6417c...`，与前一 chunk-owner wheel 的 `dbf62ac7.../811f5db2...` 不同。公开默认路由仍为单组 C32，PC、owner、prefetch 三层独立显式开关；C64/CP 回退未修改。

直接 Python FP64 八项全部通过，归一化 RMSE 与前一 owner wheel 逐项相同，非有限值为零：定长 `0.004135899/0.004228325/0.004208981/0.004140406`，三段变长 `0.004135499/0.004228193/0.004208493/0.004140381`，seed `20261201`。`msprof --task-time=l0` 在同 A2 的 card5 定长、card4 变长分别预热1、采样2，取完整调用 `Task Duration(us)` 中位数。C64 V2 在同 wheel、同输入和同 card 上三条 task 合计；候选每调用唯一一条 `ChunkKdaFwdFused` task，定长 H4/H8 Block Num 8/16，变长16/20。目标 card 采样前后检查无其他进程。固定稳定版和前一 chunk-owner 的旧采样亦在对应同机同 card，但不与本轮同步采样，单列作版本对照。

| 路径 | H | T | 本轮C64 µs | 固定稳定C32 µs | 前一owner µs | 本轮预取 µs | C64/预取 | 预取/owner |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 定长 | 4 | 16384 | 2272.49 | 3873.94 | 2870.68 | 2779.04 | 0.818 | 0.968 |
| 定长 | 4 | 131072 | 19240.42 | 31712.93 | 22934.71 | 22351.31 | 0.861 | 0.975 |
| 定长 | 8 | 16384 | 2928.30 | 3929.98 | 2892.22 | 2810.74 | 1.042 | 0.972 |
| 定长 | 8 | 131072 | 23461.79 | 31857.30 | 23267.84 | 22436.03 | 1.046 | 0.964 |
| 三段变长 | 4 | 16384 | 1902.09 | 2444.59 | 1864.52 | 1787.03 | 1.064 | 0.958 |
| 三段变长 | 4 | 131072 | 16240.41 | 20018.24 | 14903.70 | 14120.39 | 1.150 | 0.947 |
| 三段变长 | 8 | 16384 | 2739.74 | 2981.28 | 2639.64 | 2524.10 | 1.085 | 0.956 |
| 三段变长 | 8 | 131072 | 22037.78 | 24086.87 | 21145.10 | 20099.79 | 1.096 | 0.951 |

预取在八项全有约2.5–5.3%收益，说明已就绪的下一因子 GM→L1 搬运与 state 写回等待确实可重叠。但定长 H4 仍慢于 C64，其他六项只快约4–15%，均未达到1.8×。保留为显式候选而非默认。原始 CSV、逐次样本和 launch/blockNum 检查在服务器私有 `msprof-factor-prefetch-a2-card5-dense/`、`msprof-factor-prefetch-a2-card4-varlen/`，本地摘要 `outputs/chunk-kda-c32-design/factor-prefetch-{dense,varlen}-summary.json`。下一结构变量不能只重复因子预取，需考虑 producer 服务率和 consumer state GM 写回/递推依赖同时压缩。
