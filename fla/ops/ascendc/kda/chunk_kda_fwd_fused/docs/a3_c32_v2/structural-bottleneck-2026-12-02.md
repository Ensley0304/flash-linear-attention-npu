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
