# A3 C32 稳态瓶颈：S3 提前版

实测设备为 Ascend910_9362、CANN 9.3.0.P009。S3/S8a 与 S2 并行版 wheel SHA256 为 `77e07380c3986bd7673030baf9e8e7e36415e7e39e855f2347097b039e125f97`。它只把 AIC 的 S3/S8a 移到 `VecReady(j,1)` 之前，S4 和 S7 通知仍在原位置，C64/CP 回退和单 MIX launch 未变。Python FP64 方程对照的定长、三段变长八项无非有限值，误差与前一版逐项相同；这不是 ATK 判定。原始数据：服务器 `/data/codex-kda-c32-a3-v2/fp64_s3_before_s2_all8.json`、本地 `outputs/chunk-kda-c32-design/fp64-s3-before-s2-all8.json`。

完整调用使用相同输入与实际设备、预热一次、采样两次、逐调用 Task Duration 中位数。C32 每次恰好一条 `ChunkKdaFwdFused`，C64 V2 每次恰好三条 Prepare/FwdH/Finalize。变长固定 `cu_seqlens=[0,T/8,3T/8,T]`；下表周期按最长连续段的 chunk 数折算，体现递推关键链，不是全卡吞吐。原始摘要：服务器 `/data/codex-kda-c32-a3-v2/msprof_s3_before_s2_all/summary.json`、本地 `outputs/chunk-kda-c32-design/msprof-s3-before-s2-all-summary.json`。

|路径|H|T|C32/C64 (µs)|比值|最长段 chunk|C32 µs/chunk|目标 µs/chunk|
|---|---:|---:|---:|---:|---:|---:|---:|
|dense|4|16384|7460.88/2419.46|3.084|512|14.57|2.36|
|dense|4|131072|61014.65/20194.63|3.021|4096|14.90|2.47|
|dense|8|16384|7617.95/3133.68|2.431|512|14.88|3.06|
|dense|8|131072|60412.30/24716.71|2.444|4096|14.75|3.02|
|varlen|4|16384|4731.49/2074.65|2.281|320|14.79|3.24|
|varlen|4|131072|38056.25/17013.68|2.237|2560|14.87|3.32|
|varlen|8|16384|5653.08/2895.64|1.952|320|17.67|4.52|
|varlen|8|131072|45308.00/23211.34|1.952|2560|17.70|4.53|

H4/T16K dense 的 `msprof --aic-metrics=PipeUtilization` 两次采样 Task Duration 为 7503/7601 µs，AIC Fixpipe 3807/3851 µs，MAC 1018/1018 µs，MTE1 872/872 µs；AIV Vector 3134/3133 µs、Scalar 2549/2527 µs。各单元可并行，不能相加作总时间；同一单元的忙碌时间却构成该单元工作的下界。即使把所有 AIC/AIV 等待完全隐藏，现有 Fixpipe 工作约 3.8 ms 仍超过此项 1.21 ms 的半数基线目标三倍。前一 S1 版 Fixpipe 约 3.76 ms，S3 提前后保持约 3.8 ms：本次 25% 的完整调用收益来自重叠 S2 与 S3/S8a，没有减少写回工作。原始 CSV：服务器 `/data/codex-kda-c32-a3-v2/pipe_s3_before_s2/PROF_*/mindstudio_profiler_output/op_summary_*.csv`、本地 `outputs/chunk-kda-c32-design/pipe-s3-before-s2-op-summary.csv`。

当前每 chunk AIC 按源码发起约 41 次 MMAD、55 次 Fixpipe、41 次 `PIPE_ALL`：S1 为 6/6/6，S3 为 1/16/1，S8a 为 16/0/16，S5 为 1/16/1，S6 为 1/1/1，S8b 为 16/16/16。`L0A=8 KiB`、`L0B=32 KiB` 是单槽，GM record 双代及 L1 两代并不构成 L0 双输入缓冲。单独提前 D 或 Delta 通知可减少等待，却不能将 3.8 ms Fixpipe 忙碌时间降到目标以下。下一高收益实验应改变整块/半块 MMAD 与 Fixpipe 的几何形状，并验证 L0C E 的布局和直接 BSND 输出；随后再做跨 chunk 事件驱动流水及 L0 多消费者调度。

目标 CANN 安装头文件 `include/ascendc/basic_api/interface/kernel_struct_fixpipe.h` 明确 `FixpipeParamsV220(nSize, mSize, srcStride, dstStride, reluEn)`；仓内 Arch22 Finalize 的完整输出也按 `N=128, M=validRows` 调用。此前 S3 一次完整 ND Fixpipe 的隔离探针出现相邻 head 写入与后续 E/output 破坏，必须用正确参数顺序、L0C NZ 排布和容量重新定位，不应永久认定只能 16×16 写回。该根因尚未经重跑证明。

A5 当前源码 `arch35/chunk_kda_fwd_fused/chunk_kda_fwd_32_common.h` 定义一组四个 C32 chunk（128 token）；`chunk_kda_fwd_32_vec.h` 与 `chunk_kda_fwd_32_matmul.h` 的 `RunPipelineStages` 将不同 iter 的准备、score、逆、state/output 和写回交错，`pipelineStages=2` 有首尾排空，`SyncCV` 分别管理 ready/release。组与组连续推进，无 group barrier。Arch22 当前仅将 S0(j+1)、S1(j+1) 适度提前，多数 Cube/Vector 阶段仍逐 chunk 串行。A5 排布为调度参考，不能直接复制其 RegBase API 或把 A5 测量代替 A3。

## 整块投影实验：Fixpipe 不再是唯一主瓶颈

当前结构候选 wheel SHA256 为 `f11728cf88142bf4075e4aabceb9b0c57c567927a601af108d8286dc13da6bf6`。S3、S8a 和 S8b 改为完整 32×128 MMAD，S3/S8b 分别一次完整 Fixpipe；E 保留 NZ L0C，S8b 在 E 原位累加并按 BSND 实际行距直写。每 chunk AIC 源码发起量约从 41 MMAD / 55 Fixpipe / 41 `PIPE_ALL` 降为 11 / 25 / 11。此前完整 Fixpipe 探针误将 host `.o` 交给 ACL runner，不是有效的 device binary；本次从 `.o` 提取 `.aicore_binary` 后，完整 S3、S8a/S8b 及组合探针均通过，未出现相邻 head 写入。完整融合 wheel 的定长、三段变长八项 Python 输出与先前 FP64 对照过的 wheel `77e07380...` 对相同种子逐位一致、无非有限值；这不是新增 ATK 判定。比较脚本为 `tests/check_chunk_kda_fwd_c32_a3_checkpoint.py`，原始报告见 `/data/codex-kda-c32-a3-v2/checkpoint_outputs/compare_f11728cf.json` 和本地 `outputs/chunk-kda-c32-design/checkpoint-full-projection-compare.json`。

在同一 Ascend910_9362 物理 die6 上，`msprof --task-time=l0 --ai-core=off` 预热一次、采样两次，C32 每次一条融合任务，C64 每次三条 Prepare/FwdH/Finalize。定长/变长的输入、head、总 token 数保持一致，变长为 `[0,T/8,3T/8,T]`。

|路径|H|T|C32/C64 (µs)|比值|
|---|---:|---:|---:|---:|
|dense|4|16384|6937.0/2479.8|2.797|
|dense|4|131072|56864.7/20096.6|2.830|
|dense|8|16384|7079.3/3131.1|2.261|
|dense|8|131072|56706.0/24411.8|2.323|
|varlen|4|16384|4320.4/2059.2|2.098|
|varlen|4|131072|35234.2/17122.8|2.058|
|varlen|8|16384|5272.3/2858.4|1.844|
|varlen|8|131072|42337.5/22482.6|1.883|

八项均未达到 ≤0.5。原始摘要在服务器 `/data/codex-kda-c32-a3-v2/msprof_full_projection_die6_all/summary.json` 和本地 `outputs/chunk-kda-c32-design/msprof-full-projection-die6-summary.json`。初次在物理 die1 的 profiling 没采到 `device_1/data`，因此没有 `op_summary`，不得将该次运行当作性能数据；改用空闲 die6 后采集正常。

H4/T16K dense 的 die6 pipe 采样中，AIC Fixpipe 约 1.40–1.44 ms（原版约 3.8 ms），MAC 约 0.38 ms；AIV Vector 约 3.13 ms、Scalar 约 2.47–2.50 ms，几乎未变。它们是各单元忙碌时间，不能相加。当前同机 C64 半数门槛为 1.24 ms，仅 AIV Vector 工作就约为门槛的 2.5 倍。因此继续减 AIC tile 数即使完全隐藏 Cube 等待，也不足以达到目标。下一项需要量化 AIV 的 S0/S2/S4/S7 分段耗时与等待，优先评估将 S0(j+1) 从 S7(j) 关键链移开、两 AIV 在同一 chunk 上分工，以及 A5 式跨 iter 事件驱动流水；不能未经计时把局部通知提前当作数倍收益。原始 pipe CSV 为服务器 `/data/codex-kda-c32-a3-v2/pipe_full_projection_die6/PROF_*/mindstudio_profiler_output/op_summary_*.csv` 和本地 `outputs/chunk-kda-c32-design/pipe-full-projection-die6-op-summary.csv`。
