# C32 quartet 消费者 FIX→MTE1 定向完成实验

基线 `935e45e0`，只对 H4 定长 quartet 的 `S5 Y`→`S6 Delta` 交接做一项变更。其余六项、默认单组 C32、C64 V2、CP 均走原实现。设备验证门槛为 B1/K=V128、H4/8×T16K/128K 的定长与三段变长八项；Python 对原 FP64 已验 checkpoint 的逐位比较，单 kernel/launch，以及同卡完整 C64、固定稳定版和 `935e45e0` quartet 对照。实验若无整核收益便撤回。

## 五处 PIPE_ALL 的读写者

| 位置 | barrier 前最后写入 | 下一个真实读者或覆盖者 | 当前已有定向完成 | 判断 |
|---|---|---|---|---|
| `projection.h:115` S3 `ProjectState32<false>` / S8a `ProjectState32<true>` | S3 FIX 写 GM D；S8a M 写保留 E L0C | S3 AIV 读 D；S8a S8b 对 E 累加 | `FIX_M`、S3 调用者 `CrossCoreSetFlag(...,PIPE_FIX)` | 两种调用共用此处 barrier，当前不改 |
| `y.h` S5 `ComputeY32` | FIX 把短 L0C 的 Y 转 BF16 写 L1 NZ | S6 的 MTE1 从 Y L1 读到 L0B；随后 S8b 再读 | `FIX_M` 只同步到 M，**不**给 MTE1 建立 FIX→MTE1 边 | 选此处：以 `FIX_MTE1` 替代 `PIPE_ALL` |
| `delta.h` S6 `ComputeDelta32` | FIX 写完整 FP32 Delta GM | consumer AIV 等 `CubeReady2` 后 GM→UB；AIC 后续覆盖 Delta L0C | `FIX_M`、调用者在输出后 `CrossCoreSetFlag(...,PIPE_FIX)` | 当前不改通知/全排空 |
| `score.h:106` S1 `BuildScore32` | FIX 写 GM score | producer AIV 读取 score；下一 score 覆盖 L0C | `FIX_M`、调用者 score-ready | 需结合 GM 完成与下一个 MMAD 审查，当前不改 |
| `projection.h:162` S8b `AccumulateOutput32` | FIX 写最终 BF16 输出 GM | Host 在 kernel 完成后读取；后续 chunk 复用 E L0C | `FIX_M`；kernel 结束的完成语义另需核验 | 当前不改 |

S3/S8a/S5/S6/S8b 的 L0A/B 单槽复用需要 `MTE1_M` 保证新输入就绪，并在下一次 MTE1 覆盖前等上一个 MMAD 完成读取。首版只增加 FIX→MTE1，仍让 S6 的 Kres load 提前覆盖 L0A/B，H4T16 与 checkpoint 出现 8,386,264 个 BF16 mismatch、最大绝对差 0.00482。第二版在 S5 MMAD 后增加 `M_MTE1` set，S6 第一次 L0 load 前 wait，但仍把 `FIX_MTE1` wait 放在 Kres load 后；H4T16 差异完全相同。这证明新增 M→MTE1 边不足以使该重叠正确，尚不能断定具体硬件原因。第三版把 `FIX_MTE1` wait 也移到 **第一次** S6 L1→L0 load 前，H4T16 和完整八项均与已通过 FP64 的 checkpoint 逐位一致。当前证据说明 S5 FIX 完成前允许任何 S6 L1 读取不安全，故第三版不声称拥有原计划的 Kres/FIX 重叠。S8a 的 E、S5 的 Y、S6 的 Delta 使用独立 L0C bank。生产路由无额外 GM；`M_MTE1` 与 `FIX_MTE1` 各在现有 event ID 0 上每 chunk 一次 set/一次 wait，下一 chunk 前已消费。

目标 CANN 9.2.0 的 `aarch64-linux/ascendc/include/basic_api/impl/kernel_event.h` 在 `SetFlagImpl` 约第 973 行、`WaitFlagImpl` 约第 1080 行把 `HardEvent::FIX_MTE1` 映射到 `SetFlagInternal<PIPE_FIX,PIPE_MTE1>` / `WaitFlagInternal<PIPE_FIX,PIPE_MTE1>`；A3 CANN 9.3.0.P009 对应约第 1097/1225 行。两版 `PipeBarrierInternal<PIPE_ALL>` 均下发 `pipe_barrier(PIPE_ALL)`。这些是目标架构的实际头文件，不借用 A5 空实现推断。

## 最小事件变更

仅 quartet 专用模板分支：S5 MMAD 后发布 `M_MTE1`，完成所有 Y Fixpipe 后保留现有 `FIX_M` set/wait 保护短 L0C，再发布 `FIX_MTE1` 并取消该分支的 `PIPE_ALL`。S6 第一次 L0 load 前依次等待 `M_MTE1`、`FIX_MTE1`，之后才搬 Kres 和 Y。其余既有 MTE1→M、M→FIX、FIX→M 事件、跨组通知和数学舍入均不动。这保留 FIX→MTE1 完成约束，但不允许 S6 Kres 读取与 S5 FIX 重叠。

`FIX_M` 单独不能替代此边，因为其 Wait 目标是 PIPE_M，而下一消费者是 PIPE_MTE1；`PIPE_M` 的等待指令不会自动变成 MTE1 的等待。反过来只用 `PIPE_MTE1` 源屏障也不能确保 FIX 写 Y 完成。先用此一处定向完成验证，若八项精度、launch 或性能不成立，保持基线并归档失败证据。

## A2 完整候选验证

设备 `Ascend910B3` 物理 card 2，CANN 9.2.0；私有候选 wheel SHA256 `18e44c2577472483b0e073fce03997f14b080b196b7eff813324e3abc53cacdc`。`KDA_A2_C32_DEV=1` 仅在独立 venv 中打开 Arch22 内部测试路由；H4 定长 quartet 仍由 opt-in 控制，默认公共支持范围不变。`tests/check_chunk_kda_fwd_c32_a3_checkpoint.py` seed 20261201 对直接 FP64 已验的基线 checkpoint：四 shape × 定长/`[0,T/8,3T/8,T]` 三段变长八项全部逐位相同，max_abs=RMSE=0，非有限值 0。此检查只是等价性，原 FP64 数值阈值由该 checkpoint 的既有直接验证继承，未放宽。

同卡 `msprof --task-time=l0` 完整调用，预热 2、采样 5；C32 每次 1 个 `ChunkKdaFwdFused` task，C64 每次 3 个 Prepare/FwdH/Finalize task，H4 定长 quartet BlockNum=16。候选、固定 `935e45e0` wheel 和 C64 三方均在 card 2 分别采样；每行同机同卡、同脚本输入 seed，按 Task Duration 的调用中位数比较。候选与 C64 的中位耗时如下。原始 CSV 和设备占用审计分别归档在 `outputs/chunk-kda-c32-design/msprof-directed-y-wait-card2-v2-raw-csv.tgz`、`msprof-directed-y-stable-card2-raw-csv.tgz`，两份汇总是同目录的 `directed-y-wait-card2-summary.json`、`directed-y-stable-card2-summary.json`。候选源码 diff 另存 `directed-y-rejected.patch`；这些产物不是默认路由。

| case | 候选 μs | C64 μs | C64/候选 |
|---|---:|---:|---:|
| H4 T16K 定长 | 2247.38 | 2240.58 | 0.997 |
| H4 T128K 定长 | 17807.38 | 19158.48 | 1.076 |
| H8 T16K 定长 | 2844.80 | 2923.76 | 1.028 |
| H8 T128K 定长 | 22609.48 | 23469.52 | 1.038 |
| H4 T16K 变长 | 1758.76 | 1899.06 | 1.080 |
| H4 T128K 变长 | 13930.72 | 16333.24 | 1.172 |
| H8 T16K 变长 | 2480.04 | 2669.00 | 1.076 |
| H8 T128K 变长 | 19597.34 | 21622.10 | 1.103 |

| case | 候选 μs | 固定 935e μs | 候选/固定 |
|---|---:|---:|---:|
| H4 T16K 定长 | 2247.38 | 2249.30 | 0.9991 |
| H4 T128K 定长 | 17807.38 | 17751.40 | 1.0032 |
| H8 T16K 定长 | 2844.80 | 2843.22 | 1.0006 |
| H8 T128K 定长 | 22609.48 | 22642.16 | 0.9986 |
| H4 T16K 变长 | 1758.76 | 1762.34 | 0.9980 |
| H4 T128K 变长 | 13930.72 | 13941.92 | 0.9992 |
| H8 T16K 变长 | 2480.04 | 2465.08 | 1.0061 |
| H8 T128K 变长 | 19597.34 | 19544.14 | 1.0027 |

**结论：撤回。** 安全定向完成所需的提前等待取消了原计划的 Kres/FIX 重叠，八项候选/固定差异为 -0.20% 至 +0.61%，无可确认整核收益，且离 1.8× 目标远。保留完整负面证据，生产代码恢复 `935e45e0`；不能从这次结果外推其它四处 `PIPE_ALL` 的收益。S8a `ProjectState32<true>` 已有 `M_MTE1` 在 helper 尾部等待 MMAD，随后 S5 同一 M 管线顺序使用另一个 L0C bank；其 `PIPE_ALL` 很可能只剩发射/排空成本，但没有可供隐藏的生产任务，不为这一处继续做独立八项小轮。S1 score 的 `PIPE_ALL` 每 chunk 两次，但处在 producer；S3/D、S6/Delta 和 S8b/输出均涉及 GM 完成或跨组/host 消费，不能仅凭现有 M/FIX 事件删除。下一轮应回到真实关键链的工作量或交接分析，而非机械扫描所有 barrier。
