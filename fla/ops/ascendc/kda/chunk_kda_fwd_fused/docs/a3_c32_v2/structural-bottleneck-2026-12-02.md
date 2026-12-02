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

## 批量 S2 实验

基于仓内 Arch22 Prepare `LeafInverse32` 已使用的批量 Gather/Brcb 模式，S2 将 32 次逐列 Gather、31 次逐步 Brcb 改为一张 32×32 列主序 Gather 表及 31 列一次 Brcb；矩阵求逆仍由单 AIV owner 执行。S1 未写的上三角在 S2 的 UB 中先清零，不能直接批量读取未初始化 GM。S2 scratch 峰值落在原 68 KiB Work 槽内。wheel SHA256 为 `5376d82241139d17b881cd9225910c97db259f6e66c38173574f2710d43d7f0a`。H4/T16K 定长的直接 Python FP64 方程诊断与前版误差一致；八项定长/三段变长输出对 FP64 对照 wheel 逐位一致、无非有限值。原始比较在服务器 `/data/codex-kda-c32-a3-v2/checkpoint_outputs/compare_5376d822.json` 与本地 `outputs/chunk-kda-c32-design/checkpoint-batched-s2-compare.json`。

同一 die6、相同输入重新配对 C64 V2 完整调用，预热一次采样两次，每次 C32 一条/C64 三条。比值 dense H4/T16K `2.579`、H4/T128K `2.588`、H8/T16K `2.105`、H8/T128K `2.131`，三段变长依次 `1.890/1.899/1.686/1.693`，八项仍未达 `≤0.5`。原始摘要在服务器 `/data/codex-kda-c32-a3-v2/msprof_batched_s2_die6_all/summary.json` 与本地 `outputs/chunk-kda-c32-design/msprof-batched-s2-die6-summary.json`。H4/T16K 的 AIV Vector 忙碌时间从前版约 3.13 ms 降到约 2.90 ms，AIC Fixpipe 仍约 1.4 ms；单纯削减 S2 barrier 只改善约 8–9% 的完整调用，离目标需要的数倍改进很远。下一更高收益结构候选是 S0 32 行串行 prefix 的并行扫描，以及跨 chunk 的 A5 式阶段排布；并行扫描改变 FP32 求和顺序，必须重新核对误差，不能靠逐位继承。

`msprof op simulator --soc-version=Ascend910_9362` 的合法 T16K 输入在 3 分钟超时后保存了约 420 µs 的**局部快照**，AIC 与两条 AIV lane 均存在，不能把快照当成完整 kernel 耗时。原始目录为服务器 `/data/codex-kda-c32-a3-v2/simulator_full_projection_t16k_a3/`。T128 输入被正式 Python/Host 固定候选门禁拒绝；为诊断暂时放宽 Python T 门禁后，Host 仍拒绝，Python 文件随后已按 SHA256 核实恢复。未从这些失败入口提取性能结论。

S0 五轮双缓冲并行 prefix 扫描也做了单变量诊断：H4/T16K 定长和三段变长的 Python FP64 方程误差与批量 S2 版接近、无非有限值；但相同 die6 的 H4/T16K C32 两次任务时长为 `6318/6323 µs`，AIV Vector 约 `2.895 ms`，与批量 S2 版 `6296/6349 µs`、AIV Vector 约 `2.901 ms` 基本相同。扫描减少串行 barrier 的同时增加了跨全矩阵的数据处理，未改善完整关键链；该源码实验已撤回，目标环境已重装并用 kernel `.o` SHA256 核实恢复到 wheel `5376d822...`。该诊断包只构建目标 op，CPack 因缺少公开 ACLNN exports 失败，故其编译产物仅用于本次隔离 OPP 替换诊断，不能作为可发布 wheel 或八项验证。
