# C32开发期验证计划与证据

> 2026-12-04 当前增量为固定 P8+C8 的 V128 输出延后一代，设计和门禁见
> [fixed-v128-lag-a5-alignment-2026-12-04.md](fixed-v128-lag-a5-alignment-2026-12-04.md)。
> 下文为历史开发记录，不代表当前仍有这些 NaN/地址故障。当前精度使用原输入和
> 原 `mixed_tolerance_bm` Python comparator（不跑 ATK runner）；attention 输出与
> 额外 FP32 final-state 辅助指标分开，后者原基线也有严格 mixed 失败。
> 当前八项1.8×目标仍未达到。本轮 raw/source/object/PID/trace 与最终表另行归档，
> 不把组件模拟图、A2 机制或 P12 核数收益计作 A3 固定映射的完整验收。

> **验收范围**：以[四个固定性能case](performance-cases.md)为准，不再使用历史1K范围。

状态：完整 S0—S8b 已接入 Arch22 MIX kernel，修复 workspace 后八条固定路径在 A3 同输入诊断与 FP64 方程对照均输出有限值；正式 ATK 阈值未判定，性能目标八项均未达标。对应方案见design.md，唯一接口事实见api.md。

2026-12-01 当前开发版使用 Ascend910_9362、CANN 9.3.0.P009、隔离 venv `/data/codex-kda-c32-a3-v2/venv`。首个完整 wheel SHA256 `04773e4a0df3a6d3e8312c17bedd29f79e9f4c702a0c33d2e7149685a5d87b30`，包含 raw `a_log` 核内 Exp、AIV task 索引和代表性变长路由；该版本的性能数字仅用于定位，不作为合格候选。更早的旧轮次经 msprof 确认为一次调用包含 `ExpAiCore_Exp` 与 `ChunkKdaFwdFused` 两个任务，违反单 launch。去掉 L0 Exp 后的诊断 wheel SHA256 `4af0cf4d08aaff9ee0ce2b0e5c5627ca15feca0871b646108c2e511966e92495` 已由 msprof 在 H4/T16K dense 测得 3 次调用恰好 3 条 `ChunkKdaFwdFused` 任务、没有额外 Exp/转置/输出任务，单次 Task Duration 为 32657.628、32177.197、32522.870 us。该 wheel 为失败的 chunk 末尾确认诊断，不能用于精度或性能验收；变长与其余三组的 launch 数尚未核对。

同输入 C32/C64 诊断采用固定随机种子 20261201、B1/K=V128、FP32 g/beta、BF16 q/k/v、H/T 四组合；三段变长固定 `cu=[0,T/8,3T/8,T]`，段长为 T/8、T/4、5T/8。C64 仅用于同机性能和数值诊断，正式精度仍以仓库 `mixed_tolerance_bm` FP64 CPU golden 为准。当前已跑出的结果如下，时间为少量 warmup/repeat 的 Python 完整调用中位数，尚非最终 msprof 验收：

|路径|H|T|C32/C64 诊断|完整调用 C32/C64|首错|
|---|---:|---:|---|---|---|
|dense|4|16384|C32 有 1,019,904 个非有限值|31.85/2.59 ms|首个 NaN token 14368，约 chunk 449|
|dense|8|16384|归一化 RMSE 0.00662，无非有限值|32.18/3.25 ms|未做 FP64 判定|
|varlen|4|16384|归一化 RMSE 0.00649，无非有限值|20.14/2.22 ms|未做 FP64 判定|
|varlen|8|16384|归一化 RMSE 0.00661，无非有限值|24.23/3.56 ms|未做 FP64 判定|
|dense|4|131072|C32 从 token 14368 开始有非有限值|255.69/70.26 ms|未过精度|
|dense|8|131072|无法计时|—|C64 同步成功后，C32 报 AIV 507015/GM 地址异常|
|varlen|4|131072|C32 有限，C64 有 94 个非有限值|160.07/64.12 ms|需要 FP64 golden 区分|
|varlen|8|131072|无法计时|—|C32 报 AIV 507015/GM 地址异常|

这些数字不能证明八项路径任何一项通过正式精度阈值，也远未达到每项 ≤50% 的性能目标。补充隔离实验：S7 下一代 state 清零后 H4/T16K 在相同 chunk 448/449 仍突发 NaN，排除 state 跨 chunk 反馈为首错；V 缩小 100 倍、固定 gate 后首错位置不变；全零 Q/K/V 可跑完并输出全零。chunk 末尾新增 flag7 确认使变长路径触发 AIV 507015，已撤回。H8/T128K 即使全零 Q/K/V 也触发 AIV 507015。token-major 输入与输出按 chunk 重设 GM 基址的轮次仍在 H4/T16K dense 的 chunk 449 出现 NaN，且 H8/T128K 全零仍报 507015；地址累计假设不成立，该试验已撤回。C32 作为本进程首个前向调用时，H4/T16K varlen 也报 AIV 507015；旧表中有限的 varlen 结果需重新做冷启动核验。借鉴 A5 `SyncCV` 的跨核 flag 每 15 次轮换，wheel SHA256 `40684f83da34a1a5b8a24b0d31683525293117869cde137acbd3d10031813d3c` 编译通过，但三个故障仍分别复现，不能作为修复证据。

对该 wheel 的 AIV ELF 反汇编发现生成代码在原始 workspace 指针上加 `0x10000`，然后才按 task 加 `2×180 KiB`；Host 原来只申请 `taskCount×2×180 KiB`，末尾至少少 64 KiB。把 `platform.GetLibApiWorkSpaceSize()` 纳入 Arch22 workspace 申请后，wheel SHA256 `97c19149aa428338dc92b98a7d657767431b876ce5d561c305c36298db844e3b` 在同一 Ascend910_9362/CANN 环境消除了上述 NaN 与 507015 的复现。H4/T16K varlen 的 C32 首调用也通过；一次并发测试在进程 `torch.npu.set_device` 阶段发生 507033 设备子进程启动超时，顺序重跑通过，不能归因于 kernel。

修复版八条路径使用种子 20261201，C32/C64 同输入比较与 `_reference_impl` FP64 CPU 方程对照；后者不是 ATK 的 `mixed_tolerance_bm` 阈值判定。远端隔离 venv 未安装 AscendTest/CT，不能宣称正式精度通过。下表的耗时为 `msprof --task-time=l0 --ai-core=off` 预热 1 次、采样 2 次后各调用 Task Duration 之和的中位数，单次 C32 恰好 1 条 `ChunkKdaFwdFused`，C64 恰好 3 条 Prepare/FwdH/Finalize；原始 CSV 和 JSON 位于 `/data/codex-kda-c32-a3-v2/msprof_ws_matrix_all/`。

|路径|H|T|FP64 归一化 RMSE|C32/C64 msprof (us)|C32/C64|launch C32/C64|
|---|---:|---:|---:|---:|---:|---:|
|dense|4|16384|0.0041359|31537.569/2430.381|12.98|1/3|
|dense|4|131072|0.0042283|254963.075/20019.140|12.74|1/3|
|dense|8|16384|0.0042090|31989.321/3080.559|10.38|1/3|
|dense|8|131072|0.0041404|256352.868/24403.602|10.50|1/3|
|varlen|4|16384|0.0041355|19874.233/2075.828|9.57|1/3|
|varlen|4|131072|0.0042282|159204.080/17014.991|9.36|1/3|
|varlen|8|16384|0.0042085|23772.506/2867.073|8.29|1/3|
|varlen|8|131072|0.0041404|190749.569/22670.907|8.41|1/3|

上述每项 FP64 对照的 C32 与 CPU 输出均无非有限值。H4/T16K dense 的 PipeUtilization 样本单次约 32 ms，AIV Scalar 约 7.0 ms、AIC Fixpipe 约 9.1 ms，表明串行 S2 标量打包与 Fixpipe 消费值得优先优化；这不是完整逐 stage 归因。S2 列 Gather 候选结果列于下段，未计入本表。

S2 列 Gather 候选 wheel SHA256 `3f4d3d8ac1e351eb5d1a76247ac1622cdc45926e168f6f32710c5f6aa7484a81` 已编译并在同一 H4/T16K dense 输入与 FP64 方程对照下维持原输出误差：归一化 RMSE `0.0041359`、最大绝对误差 `3.19015e-5`，无非有限值。`msprof --aic-metrics=PipeUtilization` 的两次候选 Task Duration 为 `23471.391/23365.973 us`，相对 workspace 修复版同模式约 `32038 us` 降约 27%；AIV Scalar 从约 `7004` 降至约 `2421—2525 us`，AIC Fixpipe 仍约 `8966—8985 us`。H8/T128K varlen 同输入 C32/C64 诊断无非有限值、归一化 RMSE `0.006488`，Python 调用时间 `141.60/134.13 ms`；正式四 case 两路径 FP64 与 msprof 复测待做。`output_final_state=True` 的 H4/T16K dense 诊断中 C32 final state 有限、最大幅度 `0.080566`，C64 为 `0.080450`；尚未量化 state 元素误差或正式阈值。下一步试验 Delta 的完整 128×128 MMAD/Fixpipe，一次仅改变该矩阵 stage。

2026-12-02 S6 完整 128×128 MMAD 初版虽然使 H4/T16K dense 完整调用降至约 15.7 ms，但输出相对 C64 归一化 RMSE 达 0.623，因此该版不能使用。独立 S6 直调以单位基向量发现 L0B 的两个 K/16 分块被解释为相邻 N 分块：原本只应有 Delta(0,0)=32，实测 Delta(0,0)=16、Delta(0,16)=16。改为按 `[K/16,N/16,16,16]` 将 Y 的分块交错装入 L0B 后，基向量输出仅 Delta(0,0)=32；一般 BF16 输入的 128×128 输出与 CPU 点积最大绝对误差 `2.32831e-10`，无未写元素。完整融合 wheel 的重新编译与八路径精度、性能复测仍在进行，独立探针不能替代它们。

修正 S6 的完整融合 wheel SHA256 `ca7ea114071afb7c653ac73ddff05d46ccf498ce571542a504f68282ec722791` 已在 Ascend910_9362 安装。H4/T16K dense 直接对 `_reference_impl` FP64 方程的归一化 RMSE `0.004135899`，最大绝对误差 `3.19015e-5`，与已通过的 S2 候选一致。仓内 ATK 26.9.24 环境没有注册 `mixed_tolerance_bm`；本算子 executor 复用仓内 `solve_tri` 已有的兼容映射到 `SingleBenchmarkAccuracyCompare`，未修改 case 的 `standard` 或其数值阈值。以 `gen_a3_c32_fixed_accuracy.py` 生成八项、相同种子 `20261201`、变长 `cu_seqlens=[0,T/8,3T/8,T]`，ATK CPU 标杆报告 `Total Task: 8, success 8, failed 0`、`acc_pass_result:Pass`；报告 `/data/codex-kda-c32-a3-v2/atk_fixed_output/atk_output/atk_fixed_accuracy_2026-12-01-23-59-23-055523/report/atk_fixed_accuracy_reports_2026-12-01-23-59-24.xlsx` 每项 `cpu_cpu_golden_精度通过=True`、`运行结果=SUCCESS`。本证据只覆盖上述八项输入和输出 `attn_out`，不代表额外 shape、final state 或性能达标。

S5 全块 32×128 MMAD 的开发期直调在 A3 上发现 `Fixpipe` 一次写完整 L1 NZ 只覆盖部分 tile；改为从完整 L0C 按 16×16 tile 写入驻留 Y 后，独立 S5→S8b 探针最大绝对误差 `6.10352e-5`，无需预先清零 Y。该改动尚未编入上述 wheel，完整融合精度和速度仍待验证。

S5 全块 MMAD 候选 wheel SHA256 `5d7fa6db2d1440c470d58606412f982e20f52cce6957ad5045627892b1cc3d0d` 已在同一设备安装。H4/T16K dense 完整融合输出的 FP64 诊断归一化 RMSE `0.004135899`、最大绝对误差 `3.19015e-5`，与 S6 候选一致；相同输入的完整调用 msprof 中位数 C32 `14440.172 us`、C64 `2453.772 us`，比值 `5.885`，仍未达标。该 wheel 的八项固定 ATK CPU 标杆再次 `8/8` 通过、`acc_pass_result:Pass`；日志 `/data/codex-kda-c32-a3-v2/atk_y_full_all8.log`。S5 只带来 H4/T16K dense 约 6% 改善，下一步验证 S0 对 BSND 行的单次 strided MTE2，以减少每 chunk 的逐行 DataCopy 发射。

S0 的 gate FP32 行改为 `DataCopyParams{32,16,(H-1)*16,0}`，Q/K BF16 半片行改为 `{16,8,(H-1)*8,0}`，stride 单位为 32B 块；H4/8 地址均对齐。更新后的单次 MIX 全 chunk 探针在 A3 上运行通过：`max_d=9.31323e-10`、`max_corr=0.000244141`、`max_delta=2.26868e-5`、`max_state=3.05176e-5`、`max_out=4.57764e-5`、`max_final=3.05176e-5`，`bad=0, spill=0`。这只验证该局部多 chunk 探针，不替代 8 项融合 ATK 和 msprof；对应 wheel 正在构建。

S0 strided MTE2 融合 wheel SHA256 `f189a724a32f5e7805982833643989949a3ea4db4188a91cdb2e9ade9ce560f4` 已在同一 A3 安装，八项固定 ATK CPU 标杆再次 `8/8` 通过、`acc_pass_result:Pass`，日志 `/data/codex-kda-c32-a3-v2/atk_s0_stride_all8.log`。H4/T16K dense 完整调用 C32/C64 为 `14593.698/2449.362 us`（`5.958×`）；H8/T16K dense 为 `14664.787/3116.048 us`（`4.706×`），每次调用仍分别 1/3 条 kernel。与上一版的短 case 性能相近；本改动尚未证明有稳定收益。下一候选在同一融合 kernel 中将 S0(j+1) 提前到 S4(j) 之后，使其可与 Cube S5/S6/S8b(j) 重叠；仍保持 S0(j+2) 等 S7(j) 释放旧 metadata，不增加 launch。

一代 S0 预取 wheel SHA256 `078068a699f4939b83975cb40dbc03765b1b5a68e588a47c13872ae81940058c` 已在 Ascend910_9362 安装。H4/T16K dense 的完整 C32/C64 为 `12642.2175/2449.091 us`（`5.162×`）；H8/T128K varlen `[0,16384,49152,131072]` 为 `74295.976/23098.3385 us`（`3.217×`），各自仍为 1/3 条 kernel。两项 FP64 方程对照均无非有限值：H4/T16K dense 归一化 RMSE `0.004135899`，H8/T128K varlen `0.004140382`，最大绝对误差分别 `3.19015e-5`、`5.40479e-5`。全八项 ATK 与 msprof 尚在继续，不能从这两项推断其余六项通过或达标。此预取在每轮 S4(j) 交接后读取 S0(j+1) 至相反的 metadata/GM bank，与 Cube S5/S6/S8b(j) 重叠；仍在等待 S7(j) 结束后才可能开始 S0(j+2)。

该 S0 预取 wheel 随后完成八项固定 ATK CPU 标杆，`Total Task: 8, success 8, failed 0`、`acc_pass_result:Pass`，日志 `/data/codex-kda-c32-a3-v2/atk_prefetch_all8.log`。完整八项 msprof 正在采集；接下来试验 Cube 在 S8b(j) 的 Fixpipe 完成后提前执行不依赖 state 的 S1(j+1)，使它与 AIV 的 S7(j) 重叠。下一轮 S3(j+1) 仍必须等待整份 state 的 GM→L1 交接，不允许部分 state 更新或额外 launch。

该 wheel 的完整八项 `msprof --task-time=l0 --ai-core=off` 矩阵已完成，预热 1 次、采样 2 次，每次 C32 1 条/C64 3 条 kernel，原始 CSV 与 JSON `/data/codex-kda-c32-a3-v2/msprof_prefetch_all/`。这些是开发期样本，八项都未达到 ≤0.5 目标。

|路径|H|T|C32/C64 (us)|C32/C64 比值|
|---|---:|---:|---:|---:|
|dense|4|16384|12551.10/2467.86|5.09|
|dense|4|131072|100085.94/20138.19|4.97|
|dense|8|16384|12675.27/3135.38|4.04|
|dense|8|131072|101605.61/24688.00|4.12|
|varlen|4|16384|7826.26/2104.29|3.72|
|varlen|4|131072|62730.22/17135.70|3.66|
|varlen|8|16384|9340.05/2918.41|3.20|
|varlen|8|131072|75498.48/23139.66|3.26|

S1(j+1) 与 S7(j) 重叠候选 wheel SHA256 `8d819f7ee31c0b43eb4f2f91b80b5d3baa318b079092bc0d1df4780761a9fd8c` 已在同一 A3 安装。Cube 在 S8b(j) 的最终 Fixpipe 结束后，以另一代 P/score record 计算 S1(j+1)，再等待整份 state 发布才进入 S3(j+1)；未增加 kernel launch。H4/T16K dense 与 H8/T128K 三段 varlen 的 FP64 诊断分别保持归一化 RMSE `0.004135899`/`0.004140382`，无非有限值；msprof 完整 C32/C64 分别 `10632.427/2481.690 us`（`4.284×`）与 `63732.347/23139.377 us`（`2.754×`），均仍未达目标。全八项 ATK 与 msprof 尚未完成，不能从这两项推断其余六项。

S1 提前版的八项固定 ATK CPU 标杆随后 `8/8` 通过、`acc_pass_result:Pass`，日志 `/data/codex-kda-c32-a3-v2/atk_s1_all8.log`。其八项完整 msprof 仍在顺序采集，暂不宣称剩余六项性能结果。下一候选把 S3 的 Kplus×state 全块 MMAD/Fixpipe 输出 D，保留 S8a 的 E 分 tile 驻留与原 S8b 消费次序；目标 CCEC 已编译，独立 A3 直调尚未运行，不能并入精度证据。

S1 提前版完整八项 `msprof --task-time=l0 --ai-core=off` 矩阵已完成，预热 1 次、采样 2 次，每次 C32 1 条/C64 3 条 kernel，原始 CSV 和 JSON `/data/codex-kda-c32-a3-v2/msprof_s1_all/`。八项仍全部超过 C64 的耗时，未达到 ≤0.5 目标。

|路径|H|T|C32/C64 (us)|C32/C64 比值|
|---|---:|---:|---:|---:|
|dense|4|16384|10717.85/2443.25|4.39|
|dense|4|131072|87116.24/20135.39|4.33|
|dense|8|16384|10787.70/3146.35|3.43|
|dense|8|131072|87025.47/24795.43|3.51|
|varlen|4|16384|6773.83/2103.23|3.22|
|varlen|4|131072|53208.40/17307.07|3.07|
|varlen|8|16384|8091.24/2903.15|2.79|
|varlen|8|131072|64389.41/23173.95|2.78|

S3 全块 32×128 MMAD 的独立 A3 探针发现对该形状一次完整 ND Fixpipe 虽可得到正确 D 值，却使随后 S8a/S8b 探针产生 3072 个未正确写出的值和 2048 个邻近 head 区域写入；保守地改为从全块 L0C 按 16×16 tile 做 Fixpipe 后，D 最大绝对误差 `7.27596e-11`、最终 O `1.90613e-6`，`bad=0, spilled=0`。这只验证独立探针，32 KiB L0B 的融合资源、八项精度和性能仍待编译实测。

S3 全块 MMAD/分 tile Fixpipe wheel SHA256 `59a045f344f26e25dbd79fb36734b0986440b7cd3e47efa0a467e298f2ce4810` 已在 A3 安装。H4/T16K dense 与 H8/T128K 三段 varlen 的完整融合 FP64 误差分别维持归一化 RMSE `0.004135899`/`0.004140382`，无非有限值；同输入 msprof C32/C64 分别 `9982.511/2459.811 us`（`4.058×`）与 `60012.752/23131.669 us`（`2.594×`），每次 C32 1 条/C64 3 条 kernel。八项 ATK 正在进行，不从两项推断全部通过。S7 Broadcast 候选已按仓内 Arch22 GDN 相同 API 在目标 CCEC 编译，独立设备直调尚未进行。

该 S3 wheel 随后完成八项固定 ATK CPU 标杆，`Total Task: 8, success 8, failed 0`、`acc_pass_result:Pass`，日志 `/data/codex-kda-c32-a3-v2/atk_project_d_all8.log`。S7 候选以 `Broadcast<float,2,1>` 将 64 个 gamma 复制为 64×128 FP32，再对完整 8192 元素做 Mul/Add，使用第二个 Work UB 槽的 32 KiB 广播矩阵和 4 KiB 临时区；独立 A3 直调与原 S4/S7 参考比较通过：Ccorr 最大绝对误差 `1.22048e-4`、BF16 state `6.09513e-5`、无非有限值。该 S7 变更的完整融合 wheel 正在构建，尚未通过八项门禁。

S7 Broadcast 实验 wheel SHA256 `76253321cb342ddbed210429338379ca4675847aa60a196a623e7ed0c71d2868` 在同一 Ascend910_9362 上完成八项 Python FP64 方程诊断：定长与三段变长各四项均无非有限值，最大绝对误差 `3.19e-5`—`5.40e-5`，归一化 RMSE `0.004135`—`0.004228`。脚本为 `tests/check_chunk_kda_fwd_c32_a3_fp64_matrix.py`，逐项调用 `tests/check_chunk_kda_fwd_c32_a3_fp64.py`；原始结果在 `/data/codex-kda-c32-a3-v2/fp64_s7_all8.json` 与本地 `outputs/chunk-kda-c32-design/fp64-s7-all8.json`。用户要求改用 Python 脚本后，运行中的 ATK 已停止；以上指标不是 ATK `mixed_tolerance_bm` 的通过判定。

相同 wheel 的完整调用八项 msprof 原始摘要在 `/data/codex-kda-c32-a3-v2/msprof_s7_all/summary.json`，本地副本为 `outputs/chunk-kda-c32-design/msprof-s7-all-summary.json`。每项预热一次、采样两次，逐调用 Task Duration 中位数；C32 均一条 `ChunkKdaFwdFused`，同输入 C64 V2 均三条 Prepare/FwdH/Finalize。八项均未达到 C32≤0.5×C64 目标。

|路径|H|T|C32/C64 (us)|比值|
|---|---:|---:|---:|---:|
|dense|4|16384|9953.90/2458.31|4.049|
|dense|4|131072|80182.66/20045.80|4.000|
|dense|8|16384|10031.46/3132.47|3.202|
|dense|8|131072|80529.62/24614.34|3.272|
|varlen|4|16384|6248.19/2095.18|2.982|
|varlen|4|131072|50044.26/17093.26|2.928|
|varlen|8|16384|7566.04/2895.71|2.613|
|varlen|8|131072|60009.27/23072.69|2.601|

与 S3 稳定版已测的 H4/T16K dense `4.058×` 和 H8/T128K varlen `2.594×` 相比，S7 Broadcast 的 `4.049×`/`2.601×` 没有可确认的完整调用收益，且增加 36 KiB UB 占用；本分支撤回该实验源码，保留 wheel 和数据以便复查。

### 下一轮流水依赖审查（尚未修改生产调度）

后续已把 S3/S8a 提前与 S2 重叠，并在 Ascend910_9362 上完成八项 Python FP64 诊断、八项同机完整调用 msprof 和 PipeUtilization 采样；完整数值、单 launch 证据、稳态周期和 A5 源码对照见[结构瓶颈分析](structural-bottleneck-2026-12-02.md)。下述文字保留改动前的依赖审查记录。

当前 AIC 在 `VecReady(j,1)` 后才加载 M/A 并做 S3、S8a；从源码输入看，S3/S8a 只用 S0 的 Kplus/Qplus 与旧 state，S2 的 M/A 是 S5/S8b 的输入。这是可消除的 S2→S3 人工依赖。S3 的 D 全部 Fixpipe 写出后才可通知 AIV S4；现有 `CubeReady(j,1)` 在 S8a 后发出，进一步推迟 S4。若移动通知，需保持 AIC 对 E 的 L0C 驻留与 M/A、state 的 L1 生命周期，并逐项验证 `VecReady/CubeReady` 计数。以上是代码依赖推断，尚无该改动的编译、精度或收益证据。

当前 `CubeReady(j,2)` 在 S8b 全部输出 Fixpipe 后才通知 AIV。`ComputeDelta32` 已等待完整 128×128 Delta 的 Fixpipe 与 `PIPE_ALL`，故 S7 的数学输入此时已就绪；S8b 只使用保留的 E、A、Y，可与 S7 更新整份 state 重叠。提前通知仍要核对 AIV 先执行 S0(j+1) 的顺序：预取可能使 AIV 到达 Delta 等待点过晚，不能仅凭移动 flag 认为已产生重叠。两代 metadata 和 GM record 也不等于 L0A/L0B 双槽；当前 AIC 只有 8 KiB L0A 与 32 KiB L0B 单槽，S1 每个 score tile 以及 S8a/S8b 多个 tile 都有保守 `PIPE_ALL`。A5 现行实现把连续 group 的 stage 交错展开并显式管理复用事件，没有 group barrier；Arch22 不能直接复制其 RegBase 排布。上述优化须先对完整调用采分段/pipe 证据，再一次只改一个调度变量并重新跑八项 ATK 与 msprof。

修正 S6 的 wheel 在相同 Ascend910_9362 上用 `msprof --task-time=l0 --ai-core=off` 测得以下完整调用数据，预热 1 次、采样 2 次、逐调用 Task Duration 中位数。原始 `op_summary_*.csv` 和 `/data/codex-kda-c32-a3-v2/msprof_delta_layout_all/summary.json` 保存了每项实际 kernel 集合；八项 C32 均恰好 1 条 `ChunkKdaFwdFused`，同输入 C64 V2 均恰好 3 条 Prepare/FwdH/Finalize。八项性能目标全未达成。

|路径|H|T|C32/C64 (us)|C32/C64 比值|≤0.5 目标|
|---|---:|---:|---:|---:|---|
|dense|4|16384|15341.63/2443.30|6.28|失败|
|dense|4|131072|122617.97/19901.45|6.16|失败|
|dense|8|16384|15252.58/3099.71|4.92|失败|
|dense|8|131072|123869.89/24359.03|5.09|失败|
|varlen|4|16384|9563.74/2076.30|4.61|失败|
|varlen|4|131072|76369.70/16815.58|4.54|失败|
|varlen|8|16384|11457.58/2895.43|3.96|失败|
|varlen|8|131072|92281.20/22760.82|4.05|失败|

同一 S6 wheel 的 H4/T16K dense `msprof --aic-metrics=PipeUtilization` 样本 Task Duration 约 `15.16 ms`：AIC MAC `1.66 ms`、MTE1 `1.24 ms`、Fixpipe `3.90 ms`，AIV Vector `3.58 ms`、Scalar `2.46 ms`，Cube utilization `19.877%`。各单元时间可能相互重叠，不能相加当作总耗时；低利用率与大量阶段等待提示后续须测 A5 式跨 chunk 流水，单纯加大某一 MMAD 不足以证明性能目标可达。

本分支增量状态见[implementation-status.md](implementation-status.md)。本机使用 Python 3.12 标准库执行
`python -m unittest tests/test_chunk_kda_fwd_c32_a3_inverse_math.py -v`，2 个 CPU 数学用例通过；仅检查单 owner 前代的代数结果，不是 A3 指令或整算子精度证据。

追加 `python -m unittest tests/test_chunk_kda_fwd_c32_a3_inverse_math.py tests/test_chunk_kda_fwd_c32_a3_gate_math.py -v`，共 4 个 CPU 数学用例通过；gate 用例仅检查[数值修订](design-errata.md)的实数代数与指数界限，不覆盖 BF16/Cube 精度。

原输出目录的 `python outputs/chunk-kda-c32-design/check_v2.py` 已运行，静态区间检查通过；它检查的是被 S0 指数溢出问题阻塞的原稿预算，不表示修改数值分解后的资源仍满足上限。本机无 CANN 编译器，现已在授权服务器上确认 `aclrtGetSocName()` 为 Ascend910_9362，CANN 为 9.3.0.P009。

2026-12-01 在该服务器的隔离目录 `/data/codex-kda-c32-a3-v2` 中，最初用旧 `--cce-aicore-arch=dav-c220-vec` 编译局部探针虽成功，但首个直调发生 507015。核对当前 `ccec --help` 和目标 SoC 后，改为 `ccec -xcce -c -O2 -std=c++17 --npu-arch=dav-2201`，从对象文件提取 `.aicore_binary` 后经 ACL 直调。归一化 16×128 BF16 输入的 FP32 输出与 CPU 参考最大绝对误差 `2.98023e-08`；强衰减 `-5` 的后半个 chunk 六张 BF16 因子最大相对误差 `0.00386089`、无非有限值；32 阶前代与 CPU 顺序参考最大绝对误差 `4.65661e-10`；safe gate 32 行前缀与 CPU 参考最大绝对误差 `7.62939e-06`，beta sigmoid 最大绝对误差 `5.96046e-08`，强衰减通道末端前缀为 `-159.998`、gamma 为零。首次逆矩阵探针用 UB 标量 `SetValue` 初始化单位阵得到全零，改为从 GM 明确加载单位阵后通过。

新增 S1 `__cube__` 三角 score 探针：常数、零 Q、逐行、逐通道、普通 gate 与强 gate 输入均通过；已计算的下三角两张 32×32 FP32 score 与 BF16 因子点积参考最大绝对误差 `3.72529e-09`、规范化相对误差 `8.72128e-08`，上右 16×16 tile 保持未写。开始的 `LoadData3D` 右操作数布局错误，改用 NZ 分形直接加载；复用 L0 时原局部事件仍发生旧值串扰，加 `PipeBarrier<PIPE_ALL>` 后通过。这个保守屏障的性能待完整 kernel 优化。S2 新增 `SolveScore32` 探针，输入上三角为 NaN，单 AIV 内以标量写入完整单位阵和掩码、完成 FP32 前代，再 cast BF16；M/A 对 CPU 参考的最大绝对误差分别为 `5.52535e-05`、`2.43597e-04`。S1→S2 的一次 `KERNEL_TYPE_MIX_AIC_1_2` 直调 launch 在普通/强 gate 下通过，M 最大绝对误差分别为 `4.60129e-05`/`1.65193e-07`，A 为 `7.62404e-06`/`5.09806e-06`。该测试确认了这一段的 AIC→AIV GM 交接与 owner0；它没有包含 S0、S3—S8b，也不是生产 C32 完整调用的单 launch 证据。

S3/S8a/S8b 的隔离 Cube 探针在同一 A3 上按 BF16 输入的 CPU 点积参考通过：`D=Kplus@H` 最大绝对误差 `7.27596e-11`；`E=Qplus@H` 留在 L0C，`A@Y` 原位累加并经 BF16 Fixpipe 直接写 512 元素行距的输出，最大绝对误差 `1.90613e-06`，相邻 head 区域无写入。初版按 S1 的右操作数布局直接加载 state/Y 数值错误；对 K×V 和 C×V 原始 ND 右操作数改用 16×16 分形转置后通过。该探针只验证这些 Cube 子步骤和 H4 BSND stride，不覆盖 H8、递推 state、两代缓存、完整精度或生产单 launch。

S4/S7 隔离 Vector 探针在同一 A3 上通过：FP32 beta 校正后的 BF16 值最大绝对误差 `1.22048e-4`，FP32 gamma/Delta 更新后 BF16 state 最大绝对误差 `6.09513e-5`。S5 隔离 Cube 探针将 Y 直接 Fixpipe 到 L1 NZ、随后在同一测试 launch 通过 S8b 读取，最终 BF16 输出相对 BF16 输入的 CPU 点积最大绝对误差 `6.10352e-5`。S6 隔离 Cube 探针计算 `Kres^T@Y` 的完整 128×128 FP32 Delta，16384 元素全部写出，最大绝对误差 `2.32831e-10`。这些测试均不证明完整流水的 AIC/AIV 同步或四个长序列 case 精度。

最初从 `d7fba0ca` 构建的 wheel 只用于 C64 基线，Arch22 局部头文件当时尚未接入生产 fused entry。后续上文所列 SHA256 的 wheel 已接入完整 C32。Python 为 3.12，torch/torch_npu 均为 2.10.0，导入时提示 torch_npu 低于推荐的 2.10.0.post2；保留此环境警告在精度验收记录中。

## 已有证据

- A5参考代码快照：gdn-cp-main b517e2cd。
- 历史V1静态生成器：outputs/c32-review-pipeline/build.py；其检查结果不覆盖V2。V2现有检查仅覆盖check_v2.py的静态容量与地址区间。
- 修订后容量算术：L1 200KiB、每AIV UB180KiB 候选；这些不是编译后的真实峰值。S1/S2 隔离探针只分配其局部资源，未证明完整布局可用。
- 完整 C32 已在 Ascend910_9362、CANN 9.3.0.P009 上完成固定八项 ATK CPU 标杆：S3 wheel SHA256 `59a045f344f26e25dbd79fb36734b0986440b7cd3e47efa0a467e298f2ce4810` 的日志 `/data/codex-kda-c32-a3-v2/atk_project_d_all8.log` 记录 `8/8` 和 `acc_pass_result:Pass`。先前长序列非有限值和 AIV 507015 在补足 LibApi workspace 后未复现。上一 S1 wheel 有完整八项单 launch msprof，当前 S3 wheel 仅有 H4/T16K dense 与 H8/T128K varlen 两项 msprof；其余六项性能、sanitizer 和更广泛回归仍待测。局部探针不替代融合验收。

## 测试矩阵与门禁

当前迭代精度门禁只采用 B1、N={4,8}、S={16384,131072} 的四个组合，K=V128；这四个 case 达到既定标杆和数值阈值后直接进入性能优化。非 2 幂长度及 31/32/33、127/128/129 附近边界留待支持域与回归验证，不阻塞这四个 case 的迭代，但不放宽四个 case 的阈值。

ATK 固定精度采用仓内 `mixed_tolerance_bm` 规则，当前隔离环境通过与仓内 `solve_tri` 相同的 `SingleBenchmarkAccuracyCompare` 兼容映射执行该规则；不修改用例阈值。逐stage保存Qplus/Kplus/Kminus/Kres、B/Araw、M/A、D/Ccorr/Y、Delta、state、E/Z/O，和唯一CPU标杆比较；重点检查门控强衰减、零输入、极小范数、极端beta、非零initial_state、长序列累积及非有限值。

S2先验证完整逆矩阵、owner奇偶轮换和单生产者通知，S7验证FP32更新与BF16落盘的确切舍入位置。不得仅看最终O而漏掉state漂移。固定八项已经按仓内 ATK 规则判定；更多特性仍须用同一规则验证。

同步测试覆盖两个bank多次回绕、跨group、首chunk无state、尾chunk、AIV速度不一致、输出写回反压。metadata beta/gamma不覆盖、L0C E不被短结果或Delta覆盖、GM字段不会被下一代提前重写为必检项。

CP验收必须在原通信边界和真实数据布局下执行；本地无通信的单kernel精度不等价于CP闭环通过。

## 性能测量计划

目标配置：相同输入预热20次，采样100次，每个case重复3轮；用逐次调用聚合后的Task Duration中位数报告，并记录P10/P90及轮间波动。开发期首轮基线仅预热2次、测量3次，用来固定 kernel 集合和量级；不是最终验收统计。候选实现后基线与候选共同提高到目标配置，若 profiler 开销过大则共同调整并记录。

多 kernel C64 基线：列出实际 kernel 名称，按每次调用所含 kernel 时长求和。C32 候选每次完整前向必须在 `op_summary` 中恰好出现一条融合 kernel 任务；任何预处理、初始化、转置、输出适配或 state 处理的额外 kernel 均视为单 launch 合同失败，不得只取其中一段与基线比较。同步流水诊断使用 MTE、Cube/Vector、等待等指标；端到端 CP 耗时单列。

命令模板（入口未冻结，不可直接运行）：

```text
msprof --application="python <实际同口径benchmark入口> <case参数>" --output=<输出目录>
```

具体参数必须以目标CANN安装的msprof --help校准。此模板不是测试证据，也没有在未知入口上执行。

|H|T|C64 首轮 msprof 中位数|C32耗时|当前半数门槛|
|---|---|---|---|---|
|4|16384|2456.851 us|未测|≤1228.426 us|
|4|131072|20087.259 us|未测|≤10043.630 us|
|8|16384|3073.898 us|未测|≤1536.949 us|
|8|131072|24482.151 us|未测|≤12241.076 us|

首轮命令：`msprof --output=<case目录> --task-time=l0 --ai-core=off python tests/bench_chunk_kda_fwd_c32_a3_v2.py --heads H --tokens T --chunk-size 64 --warmup 2 --repeat 3`。四个 case 均确认每次调用依次有 `ChunkKdaFwdPrepare`、`ChunkFwdH`、`ChunkKdaFwdFinalize` 三行；`tests/summarize_chunk_kda_fwd_c32_a3_msprof.py` 跳过两次预热，逐调用求三行 `Task Duration(us)` 之和，再取三次中位数。对应 `op_summary_*.csv` 位于服务器 `/data/codex-kda-c32-a3-v2/msprof_h{H}_t{T}_c64/`；汇总 JSON 归档在本地 `outputs/chunk-kda-c32-design/baseline-a3-2026-12-01.json`。H4 短 case 预热后 FwdH 单段中位数约 1896.743 us，是该 case 的最大单段耗时。

## 性能追踪表

|模型case|轮次/状态|触发证据或预计关键路径|结构决策/唯一变量|精度结果|性能前后值|瓶颈变化|依据/结论|
|---|---|---|---|---|---|---|---|
|全部|基线首轮完成|四 case 的 C64 三段式 Task Duration 见上表|固定 C64 V2，尚非 CP 端到端|C64 调用运行成功，未做 CT dual|2456.851/20087.259/3073.898/24482.151 us|H4 短 case FwdH 占主导|样本仅 3 次，候选未就绪，不能宣布可达|
|全部|设计采用|UB/L1联合FREE阻塞Prepare|分层释放|未测|未测|仅逻辑模型|metadata等待已加入设计，异步验证待执行|
|全部|设计采用|远期预取占工作槽|最多提前两个chunk LOAD|未测|未测|逻辑槽反压下降|T格数不是耗时|
|全部|设计采用|重复GM读Y|Y驻L1|未测|未测|预计少16KiB/chunk逻辑流量|需测真实带宽|
|全部|未采用|A5更细的更新流水|部分Delta/state更新|未测|未测|未知|违反当前整块边界，另议|

## 进入实现前的待闭环项

- P0：CP兼容接口与S含义；C64基线commit和kernel集合。
- P0：C32 完整前向每次调用恰好一个融合 kernel launch；S0—S8b、initial/final state 和输出布局均在内部完成。局部探针不能替代这项核验。
- P0：gate值域/稳定性、精度合同与BF16 state长序列误差。
- P0：S2单owner前代算法的性能与精度、真实临时峰值及相应同步。
- P0：metadata两代驻留的FREE约束，重新生成带该依赖的最终流水。
- P0：逐stage物理地址及所有异步并发组合合法；目标实际可用容量与flag/event配额。
- P1：CG1仅4或8个AIC组的性能可达性；不得未测就引入多head或跨chunk递推并行。
- P1：初始化、final_state、V首次读取与tail事件完全纳入调度。

回退：保留现有C64和原CP三段式路径；任何精度、死锁、空间或性能门禁失败，不替换已验证路径。

## V2新增验证

旧build.py/旧图的检查结果仅属于V1。V2需覆盖metadata阻塞S0(j+2)、S2 owner单READY、L0C E/短结果/Delta不相交、L0B多消费者及从L1重载回退。检查S8b累加不清零E，验证Fixpipe最终布局。分别比较原E+Z和L0C累加的精度与性能。空间算术检查见check_v2.py；它不替代运行时同步验证。

## 2026-12-02 Python 精度与整块投影结果

按当前用户要求，后续候选直接用 Python 脚本检查精度，不跑 ATK。单例 FP64 方程诊断入口为 `python tests/check_chunk_kda_fwd_c32_a3_fp64.py --heads H --tokens T [--varlen]`；八例顺序入口为 `python tests/check_chunk_kda_fwd_c32_a3_fp64_matrix.py --output <json>`。其 CPU FP64 参考在长序列耗时较长。为检查纯调度/投影形状改动，用 `tests/check_chunk_kda_fwd_c32_a3_checkpoint.py` 对相同 CPU 生成输入分别 `--mode capture` 和 `--mode compare`，与已经完成八项 FP64 诊断的 wheel 逐位比较 BF16 输出。当前整块投影 wheel `f11728cf...` 的八项全部 `bitwise_equal=true`、`mismatch_count=0`、`nonfinite=0`；另对 H4/T16K 定长及 H8/T128K 变长直接跑过 FP64 方程诊断。逐位检查只覆盖输出，不单独证明 final_state、其他输入或正式 ATK 阈值。

物理 die6 上相同输入、预热一次和采样两次的 `msprof --task-time=l0 --ai-core=off` 八项完整调用比值：定长 H4/T16K `2.797`、H4/T128K `2.830`、H8/T16K `2.261`、H8/T128K `2.323`；三段变长依次 `2.098/2.058/1.844/1.883`。每次 C32 一条融合任务、C64 三条任务；全部未达 `≤0.5`。原始报告和瓶颈说明见[结构瓶颈分析](structural-bottleneck-2026-12-02.md)。

随后 S2 批量 Gather/Brcb wheel `5376d822...` 的八项 Python checkpoint 输出仍逐位相等；同机重新配对完整调用比值 dense `2.579/2.588/2.105/2.131`、varlen `1.890/1.899/1.686/1.693`，C32 一次 launch、C64 三次 launch，仍全部未达目标。原始证据见[结构瓶颈分析](structural-bottleneck-2026-12-02.md)。

## 2026-12-02 共性性能攻关门禁

阶段目标先让定长和三段变长八项的 C32/C64 V2 完整调用 `Task Duration` 比值均不超过 1，再考虑模型 case 单点特化；最终每项不超过 0.5 的目标不变。H4/T16K 定长的 C64 V2 约 2.45 ms，C32 约 6.32 ms；按 512 个 C32 chunk 折算，追平需从约 12.35 降到约 4.79 µs/chunk。批量 S2 版的 AIV Vector 忙碌约 2.90 ms、AIC Fixpipe 约 1.40 ms。指标属于不同 pipe 的忙碌时间，不能相加或直接作为关键路径，但 AIV 忙碌时间本身已超过此项 1× 门槛，故只移动通知不足以保证追平。

第一项单变量实验将 S7 的 64 次逐行 `gamma.GetValue`/`Muls` 改为 8 次 Brcb repeat 和两次跨 64 行的 strided `Mul`；UB 行系数占用 Work 槽余下的 2 KiB。目标 AscendC 探针编译通过，整算子在独立环境构建和装载，run 包 SHA256 `b84489be95574da6cddbc05046395a48ee7d7e7418b80a3564aa0288fb380167`；opapi 和两份 C32 kernel `.o` 与安装 overlay 对应文件哈希相同。八项同输入 BF16 输出与已经做过 FP64 诊断的 `77e07380...` checkpoint 逐位相等，均无非有限值；H4/T16K 定长直接 FP64 归一化 RMSE `0.0041359`。同一 Ascend910_9362 die6、CANN 9.3.0.P009、预热 1 次采样 2 次，C32/C64 完整调用比值定长 `2.551/2.580/2.071/2.112`、变长 `1.885/1.893/1.633/1.704`。每次 C32 仍恰好一条、C64 三条 kernel；这项指令批量化收益仅约 0–2%，八项均未达到阶段目标。原始汇总在 `/data/codex-kda-c32-a3-v2-rowbulk-20261202/msprof_rowbulk_all8/summary.json`，本地副本 `outputs/chunk-kda-c32-design/msprof-a3-rowbulk-all8-summary.json`。下一轮需要实测跨 chunk 依赖重排，不能把本实验当作共性瓶颈已修复。

S6 完整 Delta 写出后立即通知 S7、使其与 S8b 有机会重叠的实验使用 run 包 `7654c4be...`，八项 checkpoint 仍逐位相等。die6 同口径定长 C32/C64 比值 `2.588/2.587/2.069/2.106`，变长 `1.918/1.897/1.671/1.700`；前六项初次采集后设备启动发生 `E39007/507033`，该次无算子任务，H8/T128K 定长及四个变长 case 在设备恢复后分别重新成对采集。原始目录为独立工作区的 `msprof_delta_early_all8`、`msprof_delta_early_h8t128_dense_retry`、`msprof_delta_early_varlen`。提前通知本身没有稳定收益，源码已撤回。

双 AIV 异步 S0 候选让当前 S2 非 owner 在 `VecReady(j,1)` 后计算下一 chunk 的两半 P，重复 gate/beta 只计算一次，并用下一代尚未被 S4 使用的 GM Ccorr 前 640 字节向另一 AIV 交接 beta/gamma；两 lane 仍按 `VecReady(j,2)` 再 `VecReady(j+1,0)` 的顺序通知以避免同一硬件计数器串扰。它与 Delta 提前通知组合成 run 包 `3663b1fd...`，八项 BF16 输出仍逐位相等、H4/T16K FP64 归一化 RMSE `0.0041359`，但 H4/T16K 定长完整调用 C32/C64=`6522.879/2463.130 µs`，比前版 `6268.455/2457.412 µs` 更慢，故未扩展八项性能采样，源码已撤回。失败补丁保留在 `outputs/chunk-kda-c32-design/s0-nonowner-failed-20261202.patch`。这证实把两半 S0 串到单 AIV 会延后 S4，即使 owner S7 被释放也不够；下一步需对真实融合 kernel 分段计时，再设计能同时缩短 AIV 忙碌与等待的方案。

诊断专用 run 包 `3ab36d75...` 在原单融合路径中对每条 AIV 的阶段和跨核等待用 `GetSystemCycle()` 求和，于 kernel 结束后覆盖输出首行记录；它**破坏输出，不能用于精度或正式性能验收**。H4/T16K 定长、512 个 C32 chunk、die6 的 head0 lane0 每 chunk 记录约：总 `620.0` tick，S0 `237.5`、S2（隔块 owner）`75.9`、S4 `40.9`、S7 `16.3`、等待 score `149.0`、等待 D `98.8`、等待 Delta `0.4`；其余 head/lane 量级一致。原始 8 条 lane 记录在 `outputs/chunk-kda-c32-design/a3-c32-aiv-stage-trace-h4t16.json`，诊断源码生成器与读取脚本同目录。这里只用相对占比，不能把 tick 未校准地当成微秒。S0 在单 AIV 时间轴占约 38%，score/D 两处等待合计约 40%，S7 只有约 3%，Delta 等待近零。若用同机完整调用估算，1× 的 512-chunk 门槛约 `4.80 µs/chunk`，当前 S0 段约占当前 `12.24 µs/chunk` 的 38%，接近这一整个预算；需要缩减 S0 自身工作及其后 score/D 等待，而非继续独立提前 S7 通知。诊断版本与生产版本分开，未发布。

进一步的诊断专用 S0 内部计时在相同 case 的 head0 lane0 记录 512 chunk 累计：S0 `121336` tick，gate/beta `51534`、Q/K 读取与归一化 `3215`、因子构造与 GM 写出 `66301`。诊断仍覆盖输出首行，仅用于相对瓶颈判断；原始文件为 `outputs/chunk-kda-c32-design/a3-c32-aiv-s0-subtrace-h4t16.json`。因子部分约占 S0 的 55%，gate/beta 约 42%。

把 D 完整 Fixpipe 后的 `CubeReady(j,1)` 从 S8a/M/A 读取之后移到 S3 之后，使 AIV 的 S4 可与 Cube S8a 重叠；不改变 `VecReady(j,1)` 对 M/A 消费的约束，也不增加 launch。run 包 SHA256 `51357b1a6d957fc4a9fa6816467693c195b53d68e8d0a998cf628017a18fa88b`；八项 Python checkpoint BF16 输出全部逐位相等、无非有限值。die6 相同 `msprof --task-time=l0 --ai-core=off`、预热1/采样2，C32/C64 完整调用比值：定长 `2.463/2.415/1.949/1.991`，三段变长 `1.786/1.777/1.583/1.598`，顺序均为 H4/T16K、H4/T128K、H8/T16K、H8/T128K；C32 一条、C64 三条 kernel。原始 `op_summary` 和汇总在独立服务器目录 `/data/codex-kda-c32-a3-v2-rowbulk-20261202/msprof_d_early_all8`，本地汇总副本 `outputs/chunk-kda-c32-design/msprof-a3-d-early-all8-summary.json`。相对上一版有约 5–7% 改善，但八项均未追平 C64 V2；后续仍需减少 S0 因子构造及递推链总周期。

下一项单变量实验保留前版 D 通知，只在 S0 因子构造中复用相同的 `exp(prefix-anchor)` 与 `exp(prefix)`：qScore/kScorePlus 共用前者，qPlus/kPlus 共用后者，矩阵 Exp 从 6 次减至 4 次。指数表达式、FP32 乘法及各自 BF16 Cast 边界均不变；仅延长已有 8 KiB `exponent` 的生命周期，`product` 和 6 份因子输出仍用原 UB 地址，没有新增缓冲。run 包 SHA256 `e66bc2e246a2caf04e4502c2b87247e6706cb23620f4117b1d3b01538c34ab01`，八项同输入 Python checkpoint 均逐位一致、无非有限值。die6 同口径完整调用 C32/C64 比值定长 `2.396/2.395/1.914/1.954`、三段变长 `1.751/1.752/1.559/1.578`，C32 每次一条融合 kernel。原始目录 `/data/codex-kda-c32-a3-v2-rowbulk-20261202/msprof_factor_reuse_all8`，本地汇总 `outputs/chunk-kda-c32-design/msprof-a3-factor-reuse-all8-summary.json`。收益约 1–3%，八项仍未追平；需评估把 S0 工作与当前跨核等待重叠的结构方案。

基于**指数复用版、尚未提前 gate 前缀**的诊断专用 CV 计时，H4/T16K 定长 head0 AIV 每 chunk 约总 `575` tick：S0 `223`、等待 score `188`、等待 D `29`；AIC 等待 S0 `139`、S1 score `139`、S3 `56`、S8a `18`、等待 S2 并读 M/A `100`、等待 S4 `40`、S5 到 S8b `79`。另三个 head 同量级。诊断版写坏输出且插入计时，不能作为生产耗时或把各核时间直接相加；原始文件为 `outputs/chunk-kda-c32-design/a3-c32-cv-stage-trace-factor-reuse-h4t16.json`。S5 到 S8b 合计少于 S0、S1 两段，此时不能声称只消除 S5 小 Fixpipe 就足以追平。

下一候选把 `S0(j+1)` 拆成 gate/beta 前缀与 Q/K 因子两段：每条 AIV 在完成 `S7(j-1)`、释放下一代 metadata bank 后，先计算 `gate/beta(j+1)`，再等待 `CubeReady(j,0)`、执行当前 `S2/S4`；当前 `S4` 发布后才完成 `Q/K 因子(j+1)` 并发布 `VecReady(j+1,0)`。Cube 仍按 `S3(j)→D ready→S8a(j)→M/A(j)→S5/S6/S8b(j)→S1(j+1)`，其中 `S1(j+1)` 只需因子、不需新 state；`S3(j+1)` 仍须等两条 AIV 的完整 `S7(j)` state ready。前缀独占 UB `Work+116..132 KiB`，不与当前 S2 的 `Work+0..64 KiB`、S4 的 `Work+0..24 KiB`、S7 的 `Work+0..66 KiB` 冲突；gate scratch `Work+16..32 KiB` 仅在 S2 前使用。metadata bank `j+1` 在 S7(j-1) 后释放，因子输出仍由两 AIV 写 GM 同一代的不同半块，原 `VecReady`/`CubeReady`/`StateReady` 发布顺序与计数均不变。没有新增 GM record、UB 容量或 launch。run 包 SHA256 `749f913b0200fe3aee2a4f7b6b1a38546f47d50225da47d78043098358680e8d`；八项 Python checkpoint 全部逐位相等、无非有限值，C32 每次仍一条融合任务。同机完整调用比值定长 `1.946/1.979/1.586/1.645`，三段变长 `1.446/1.450/1.305/1.325`。原始目录 `/data/codex-kda-c32-a3-v2-rowbulk-20261202/msprof_gate_prefetch_all8`，本地汇总 `outputs/chunk-kda-c32-design/msprof-a3-gate-prefetch-all8-summary.json`。八项比前版均明显改善，但仍未达到 1× 阶段门禁。

提前 gate 前缀版的**独立诊断** H4/T16K head0 AIV 每 chunk 约总 `493` tick、S0 合计 `225`、等待 score `66`、等待 Delta `39`；AIC 等 S0 `49`、S1 score `141`。相较上一诊断，AIV score 等待由 `188` 降到 `66`、AIC 等 S0 由 `139` 降到 `49`，部分等待转移至 Delta；诊断插桩不能作为生产 Task Duration。原始记录在 `outputs/chunk-kda-c32-design/a3-c32-cv-stage-trace-gate-prefetch-h4t16.json`。

S1 整块实验将每张 score 的三个 16×16 tile 合为一次 32×32 MMAD/Fixpipe，S2 在读取后先清除未使用的严格上三角；L0A 8 KiB、L0B 既有 32 KiB 中的 8 KiB、短结果 L0C 16 KiB 均满足布局，未增加缓冲或 launch。run 包 SHA256 `8b315b01c394a6b763694517b6dc360a3dec479146ac6e0c8118def3862c7f05`。初次 gate≈-5 测试 120 秒超时，随后已验证包也一度超时；原始脚本没有阶段打印，**不能据此归因**。分阶段新进程复测时 H2D/D2H、已验证包和整块候选均完成，极端输入 H4/T16K 输出逐位相等、无非有限值；常规八项 Python checkpoint 输出全部逐位相等、无非有限值。最初超时未复现，根因仍未确定，未作系统级恢复。die6 同机完整 `msprof` 的 C32/C64 比值定长 `1.726/1.723/1.383/1.397`、三段变长 `1.276/1.255/1.101/1.134`，C32 每调用一条融合 kernel、C64 三条。原始目录 `/data/codex-kda-c32-a3-v2-rowbulk-20261202/msprof_score_full_all8`，本地汇总 `outputs/chunk-kda-c32-design/msprof-a3-score-full-all8-summary.json`。八项均继续改善，但仍未达到 1× 阶段门禁；上三角溢出只用这一个 gate≈-5 输入验证，尚未覆盖其他极端输入。

整块 S1 版的独立诊断 H4/T16K head0 每 chunk：AIC S1 score 由约 `141` 降至 `47` tick，AIV 等 score 约 `0.2`、等 D `12`、等 Delta `44`，S0 仍约 `224`、隔块 owner 的 S2 平均约 `79`；AIC 等 S0 约 `54`、等 S2 并读 M/A 约 `121`。四个 head 接近，原始文件 `outputs/chunk-kda-c32-design/a3-c32-cv-stage-trace-score-full-h4t16.json`。计时只在破坏输出的诊断构建有效；AIC/AIV 时间不能相加。当前 score 已不在 AIV 关键等待上，继续缩短它的整算子上界很小；优先拆 KK→M 与 QK→A 的 ready 依赖，并评估 S0/单 owner S2 的可重叠工作。

KK-ready 单变量实验在第一次 score Fixpipe 后发布 `CubeReady(j,0)`，第二次后用独立 flag 6/7 发布 Araw；owner 在第一次通知后求 M，第二次通知后 cast A，原 `VecReady(j,1)` 仍等两者完成。run 包 SHA256 `2e10a10e82eaac9e5428c76b8e4ad6e454d1070fce779c663a72fdf9f81c6206`，八项 Python checkpoint 输出与 FP64 检查过的基线逐位相等、无非有限值。首轮 H4/T16K 极端 gate 输入在同步处超时，独立进程复测完成并逐位相等；现有证据不能确认首轮超时由 flag 协议引起。`msprof` 的 H4/T16K 定长 C32/C64 比值为 `4326.924/2463.6605=1.756`；H4/T128K 首次测量在 `rtSetDevice` 阶段返回 `507033/E39007`，没有进入 kernel，设备恢复后重新成对测得 `35526.7/20216.126=1.757`。两项均比前一稳定版 `1.726/1.723` 略差；其余六项未采集性能。本实验未进入稳定分支，差异保存于工作区外的 `outputs/chunk-kda-c32-design/kk-ready-experiment-20261202.patch`。原始日志在服务器独立目录 `/data/codex-kda-c32-a3-v2-rowbulk-20261202/` 的 `checkpoint-b-ready.log`、`msprof-b-ready-all8` 和 `msprof-b-ready-h4t128-dense-retry`。这说明只提前 M 求逆、仍将 A 与 M 绑在同一 owner/同一消费 READY 上不足以改善当前完整调用。

S0 gate 前缀单变量实验把 32 次逐行累加替换为 ping-pong 五级向量前缀扫描，复用 Div 后死亡的 16 KiB scratch，不增加 launch 或 UB。run 包 SHA256 `98c92ad0aefdee61f502e639320cf6f3d9d15aff2850e7f1bf9e2b627707f382`；八项 Python FP64 方程检查的归一化 RMSE 为定长 `0.0041361/0.0042287/0.0042095/0.0041405`，变长 `0.0041357/0.0042285/0.0042088/0.0041404`，与之前顺序前缀版相近且均无非有限值。不过重排 FP32 加法使 BF16 输出不再逐位相等，最大 checkpoint 差 `3.05e-5`。die6 同口径完整调用 C32/C64 比值为定长 `1.714/1.694/1.374/1.399`、变长 `1.245/1.248/1.116/1.127`，每次 C32 一条融合 kernel、C64 三条。相较前一稳定版仅小幅波动，H8/T128K 定长与 H8/T16K 变长略退；本实验未进入稳定分支。原始 `msprof` 在 `/data/codex-kda-c32-a3-v2-rowbulk-20261202/msprof-gate-scan-all8`，本地汇总 `outputs/chunk-kda-c32-design/msprof-a3-gate-scan-all8-summary.json`、FP64 结果 `fp64-gate-scan-all8.json`、差异 `gate-scan-experiment-20261202.patch`。下一变量检查 S0 因子构造中逐行 Sub 指令的批量化，同时保留顺序前缀数学路径。

S0 因子 `Sub` 批量化实验将三处各 16 次逐行调用改为每处两次 `BinaryRepeatParams` 广播，沿用 C64 Prepare 的接口参数与原指数/BF16 边界。run 包 SHA256 `e94d7b166a24d8c34a618889503a33625d3657a16c4fb22a02dbcd4aa09a2542`，八项 Python checkpoint 与 FP64 已检查版本逐位相同、无非有限值。die6 同口径 C32/C64 比值定长 `1.707/1.724/1.362/1.397`、变长 `1.253/1.282/1.109/1.131`，C32 一条、C64 三条 kernel；相较稳定版仍是小幅波动且部分项回退，未进入稳定分支。原始 `msprof` 在服务器独立目录 `/data/codex-kda-c32-a3-v2-rowbulk-20261202/msprof-factor-repeat-all8`，本地汇总 `outputs/chunk-kda-c32-design/msprof-a3-factor-repeat-all8-summary.json`，差异 `factor-repeat-experiment-20261202.patch`。这两次 S0 局部批量化均未解决每条 AIV 的 S0 与 S2/S4/S7 串行占用；后续优先评估跨 lane 分工和跨 chunk 排程的可实现上界。
