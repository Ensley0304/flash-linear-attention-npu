# A3 C32 V2 数值修订：居中 score 因子

2026-12-01。本文件修订 [design.md](design.md) 的 S0/S1 数值形式和静态存储表；S2—S8b 的功能分界、单 owner、整 Delta 交接、L0C 累加、两代 metadata 与 CP 回退不变。以下仍是开发候选；S0 gate/归一化/因子与 S2 逆矩阵的局部探针已在 Ascend910_9362 上编译并分别直调数值通过，完整单 launch 融合 kernel 与整算子精度门禁未通过。

## 为什么必须改

当前 C32 host 允许 `lower_bound` 为 -5。对每通道 32 个约 -5 的 gate 增量，末端 `G` 接近 -160。原稿要求把 `K*exp(-G)` 作为 BF16 Cube 输入；`exp(160)` 约 `3.07e69`，FP32 已在 `exp(88.72)` 附近达到上界。原稿的 164 KiB GM/UB 预算因此不是完整支持域上的可实现预算。Arch22 C64 Prepare 的 `ScorePayload` 采用分 band 差值和有界因子，不能把原稿的独立指数直接视为相同数值语义。

## 修订的 S0/S1 数学

对每个通道 k，令 `a_k = G_(m-1),k / 2`，其中 `m<=32`。S0 输出六张 BF16 矩阵：

```text
Qscore_i,k     = scale * Q_i,k * exp(G_i,k - a_k)
KscorePlus_i,k = K_i,k * exp(G_i,k - a_k)
KscoreMinus_i,k= K_i,k * exp(a_k - G_i,k)
Qplus_i,k     = scale * Q_i,k * exp(G_i,k)
Kplus_i,k     = K_i,k * exp(G_i,k)
Kres_i,k      = K_i,k * exp(G_(m-1),k - G_i,k)
```

S1 用前 3 张计算 `B=KscorePlus@KscoreMinus^T`、`Araw=Qscore@KscoreMinus^T`。每通道乘积的实数指数仍为 `G_i-G_j`，与原式一致。S3/S8a 分别使用原始衰减的 Kplus/Qplus，S6 使用 Kres。gamma 与 beta 的位置不变。`use_exp2` 路径需先将自然对数转换为 log2，按现有标杆的变换和舍入边界执行。

当前局部因子实现以完成 FP32 L2 归一化的 Q/K 和自然对数域 FP32 前缀为输入，直接产生六张 BF16 因子；中间不先把归一化后的 Q/K cast 为 BF16。Arch22 归一化子步骤把每 AIV 的 16×128 BF16 原始 Q/K 转为 FP32 并按行乘以 `rsqrt(sum(x²)+1e-6)`；safe gate 子步骤计算完整 32 行 FP32 前缀、gamma/anchor 和 FP32 beta sigmoid。三者分别通过目标 Vector 探针直调；这些探针不作为生产阶段拆分。S0 的真实布局输入装载、BF16 gate/beta、异步交接及三子步骤合成仍需接入，并在相同输入下核对现有标杆的舍入位置。

在已确认的 gate 区间 `[-5,0)` 内，`G_i` 单调不增，跨度最多 160；居中后的每个单独指数绝对值最多 80，低于 FP32/BF16 正指数可表示范围。这个界限只证明指数因子本身；scale、输入值域、BF16 cast、矩阵累加和长期 state 精度仍须验证。

**上三角不能照常计算后再掩码。** 当 i<j，`exp(G_i-G_j)` 可达到约 `exp(155)`，即使各 Cube 输入有限，FP32 累加也可能变成 Inf/NaN。S1 必须按 16×16 tile 只计算两个对角 tile 和一个严格下方 tile，对角 tile 的上半部在 S2 屏蔽。两个 score 各需 3 个 tile MMAD，性能代价和 score GM 写入布局需在 A3 上验证。这是比原 V2 两次整 32×32 MMAD 更重的路径，不能假设 2×目标依然可达。

## 修订的静态容量

代码常量见 `op_kernel/arch22/chunk_kda_fwd_32_layout.h`。每代 P 由 32 增至 48 KiB；其余每代 GM 字段大小不变，因此 record 180 KiB/head/bank。L1 六张 P 各两代共 96 KiB，原其它对象顺移，合计 200 KiB。当前 S0 因子子步骤每 AIV 半片同时占用归一化 FP32 Q/K 16 KiB、半片 gate 前缀 8 KiB、六张 BF16 输出 24 KiB、指数与乘积 FP32 临时 16 KiB、末行/居中向量 1 KiB，合计 65 KiB。归一化前的 BF16 Q/K 装载、平方和与广播临时区须复用因子输出/临时区，并在首次因子写入前全部结束；完整 32 行 gate 前缀也须在因子阶段之前缩减为本 AIV 的 16 行和末行向量。这个生命周期尚未在整 S0 kernel 验证。两个工作槽各 68 KiB，使每 AIV UB 总占用 180 KiB，名义剩余 12 KiB。L0C 仍是 128 KiB。

|资源|修订值|备注|
|---|---:|---|
|GM record/head/bank|180 KiB|两代；每 head 360 KiB|
|L1/head|200 KiB|两代物理地址固定|
|UB/AIV|180 KiB|含两个 68 KiB 工作槽|
|L0C/AIC|128 KiB|E 双代、短结果双槽、Delta 单槽|
|H4/H8 workspace|1440/2880 KiB|不含系统、输出及 CP 缓冲|
|GM 中转/每 chunk/head|360 KiB|读写合计，不含输入输出|

这些仍只是字节加总。S1 的三角 tile 物理布局、Fixpipe stride、S0 两个工作槽的活跃交错、event 配额、目标 CANN 可用容量以及 `exp`/BF16 数值边界尚未通过。验证前不启用 A3 C32 路由。
