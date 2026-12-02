# A3 C32 V2 开发状态

2026-12-01，基于 `267694ffd64201338d5dc186bde7f8996caef542`。本目录归档的是 V2 候选设计，不是已通过评审的运行时合同；本分支已增加 Arch22 局部代码候选和隔离验证。

## 已落地代码

- `op_kernel/arch22/chunk_kda_fwd_32_layout.h`：将 [S0 数值修订](design-errata.md)后的 GM/L1/UB/L0C 地址和代际映射写为可共享常量，并通过静态断言检查静态区间。
- `op_kernel/arch22/chunk_kda_fwd_32_inverse.h`：单 AIV 32 阶单位下三角前代。输入为列主序 `-L`、初始化为单位阵的 FP32 输出；它只负责 S2 的求逆步骤。调用者必须准备输入、管理物理地址、完成 DMA 和单 owner 通知。
- `op_kernel/arch22/chunk_kda_fwd_32_factors.h`：S0 中按通道居中的六张 BF16 因子构造。输入是已在 FP32 完成归一化的 Q/K 和自然对数域的 gate 前缀；它尚不负责原始输入读取、归一化、gate 激活、beta/gamma 或 GM 交接。Q/K 保留 FP32 至因子输出的最终 BF16 cast，避免额外舍入。
- `op_kernel/arch22/chunk_kda_fwd_32_norm.h`：S0 的 16×128 BF16 Q/K 逐行 L2 归一化到 FP32 子步骤；不作中间 BF16 cast。完整 gate、beta 和异步缓冲交接仍待实现。
- `op_kernel/arch22/chunk_kda_fwd_32_gate.h`：S0 在 FP32 中执行 safe gate 激活、完整 32 行前缀、末行/居中向量/gamma 及 32 个 beta sigmoid；当前只覆盖 FP32 raw gate/beta 子步骤，完整寻址与 BF16 gate/beta 仍待融合接入。
- `op_kernel/arch22/chunk_kda_fwd_32_score.h`：S1 的三张居中因子 GM→L1、两张三角 score 的 16×16 Cube MMAD 与 FP32 Fixpipe。上右 tile 不计算，S2 不得读取。当前复用 L0 后需保守的 `PIPE_ALL` 屏障；隔离 A3 测试在强 gate 下通过，仍未与完整流水的资源与同步合并。
- `op_kernel/arch22/chunk_kda_fwd_32_solve.h`：S2 单 owner 在本次执行内构造单位阵、完整下三角 mask/`-L` 并调用前代，最后输出 BF16 M/A。输入上三角不读取；标量初始化的设备直调已通过，性能与长期递推精度未测。
- `op_kernel/arch22/chunk_kda_fwd_32_projection.h`：S3 的 Kplus@state、S8a 的 Qplus@state 驻留 L0C、S8b 的 A@Y 原位累加与最终 BF16 Fixpipe。目标 A3 隔离测试已验证 K×V 右操作数需分形转置，BSND 512 元素行距直写未覆盖相邻 head；仍未接入完整流水及 H8 实际行距。
- `op_kernel/arch22/chunk_kda_fwd_32_update.h`：S4 的半片 FP32 beta 校正、S7 的 64 行 FP32 gamma/Delta 更新和 BF16 state 落盘；A3 隔离探针通过，完整 Delta 同步与双 buffer 生命周期仍待集成。
- `op_kernel/arch22/chunk_kda_fwd_32_y.h`：S5 在 A3 以 Fixpipe 把 BF16 Y 从 L0C 写入驻留 L1 NZ，隔离测试随后以 S8b 消费该 L1 Y 并通过。
- `op_kernel/arch22/chunk_kda_fwd_32_delta.h`：S6 在 Cube 计算完整 128×128 FP32 Delta 到 GM；A3 隔离测试 16384 元素均写出并通过。生产路径必须等全部 Fixpipe 完成才允许 S7 读取。
- `tests/compile/chunk_kda_fwd_c32_a3_{score,solve,score_solve_mix}_probe.cpp` 及对应 ACL runner：`__cube__`、`__vector__` 和一次 MIX launch 的隔离校验；MIX 只覆盖 S1→S2，不代表生产完整 C32 只有一次 launch。
- `tests/compile/chunk_kda_fwd_c32_a3_projection_probe.cpp` 及 ACL runner：隔离验证 S3/S8a/S8b 的 Cube 数值、L0C 累加和输出 stride；它不是额外的生产 kernel。
- `tests/compile/chunk_kda_fwd_c32_a3_{update,y,delta}_probe.cpp` 及 ACL runner：隔离验证 S4/S7、S5 L1 驻留和 S6 整 Delta；它们只在开发期分别运行，不是生产热路径的分阶段 launch。
- `tests/compile/chunk_kda_fwd_c32_a3_{inverse,factors,norm,gate}_probe.cpp` 及对应 ACL runner：仅用于目标 CCEC 与局部数值验证的 Vector 探针；各自单独启动测试，不是生产 C32 的 stage kernel。生产路径必须为一次 AIC/AIV 融合 launch。
- `tests/test_chunk_kda_fwd_c32_a3_inverse_math.py`：标准库 Gauss-Jordan 逆矩阵与残差比较，验证上述前代的数学顺序。
- `tests/test_chunk_kda_fwd_c32_a3_gate_math.py`：检查强衰减边界和居中按通道 score 因子的因式分解。

`arch22/chunk_kda_fwd_32.h` 现已把 S0—S8b 接入一个 MIX kernel，A3 op 注册、tiling、aclnn 和 Python 固定候选路由已经接通。当前固定候选使用单 task/head、两条 AIV 与一条 AIC、两代 GM record，原 C64 V2 和 CP 路径保留。固定四种 H/T 组合的定长和三段变长均已通过现有 ATK CPU 精度标杆；同机完整调用的性能仍未达目标，不能替换 C64 默认路径。

## 主线重新核对后的实现门禁

1. `ChunkKdaFwdFused` 的 op definition 仅注册 `ascend950`；kernel 仅在 `__NPU_ARCH__ == 3510` 调用 A5 实现。A3 要独立的 kernel、tiling 和注册，不能只改路由条件。
2. `aclnnChunkKdaFwdV2` 的 C32 分支在 `RunChunkKdaFwd32Fused` 对非 DAV_3510 显式报错。C64 V2 分支由 `ChunkKdaFwdPrepare -> ChunkFwdH -> ChunkKdaFwdFinalize` 组成，允许按 output mode 产出 `w/u/v_new/h` 等中间结果。C32 路由拒绝保存值，不能替换依赖这些中间结果的 CP 边界；CP 路径保持原样。
3. A3 现有 Prepare 的 Arch22 `LeafInverse32` 已使用 `Brcb` 和 `MulAddDst` 完成两张独立 32 阶前代；本候选借用其 API 模式。S0 子步骤、S1/S2 局部探针及 S1→S2 MIX 探针已在 Ascend910_9362 服务器用 CANN 9.3.0.P009 的 `ccec -xcce -c -O2 --npu-arch=dav-2201 -std=c++17` 编译并分别直调数值通过，误差见 [validation.md](validation.md)。旧 `--cce-aicore-arch=dav-c220-vec` 对象曾在直调时触发 507015，不作为有效运行证据。A5 的 RegBase `vec_tril_inv1/2` 不是 Arch22 可直接复用实现。
   [Brcb 官方 API](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0089.html) 的 32B 起址及 repeat 参数与此候选一致；目标实际安装 CANN 9.3.0.P009。
4. 设计中的独立 `exp(-G_i)` 对允许的强衰减 gate 会溢出：若每步为 -5，C32 末端 `-G=160`，超过 FP32 `exp` 的有限范围。已补充[按通道居中的 S0/S1 修订](design-errata.md)与 180 KiB GM record、200 KiB L1、180 KiB UB 候选预算；S1 三角 tile 已在隔离强 gate 探针验证，仍必须核对与 C64/CPU 整算子标杆的 BF16 舍入差异及真实性能。
5. 仓内 Arch22 `chunk_kda_fwd_finalize_cube.h::StoreOutput` 已使用 `FixpipeParamsV220` 的 `dstStride` 支持 head-major/sequence-major 输出；仓内 Arch22 `solve_tri_cube.h` 已使用 `cmatrixInitVal=false` 累加。但本候选的 L0C `E + A@Y` 组合、具体输出 stride、200 KiB L1/180 KiB UB、事件编号与最坏交错仍只做了静态预算。四个局部 Vector 探针通过不证明融合 AIC/AIV 同步与空间合法；若 Fixpipe 无法直接写目标布局，不得引入额外输出 kernel。
6. 从旧参考提交 `b517e2cd` 到当前主线，A5 C32 改了 BSND 输出寻址和 beta FP32 保留位置，并将一个 block 限定为一个 task；旧快照不能继续作为逐行代码基准。Arch22 C32 必须按当前实际输出 stride 和 beta 舍入边界重新验证。

## 下一闭环

workspace 申请增加 `GetLibApiWorkSpaceSize()` 后，早期长序列 NaN、AIV 507015 和变长冷启动异常均未复现，详见 [validation.md](validation.md)。S2 列 Gather、S6 完整 128×128 MMAD、S5 全块 MMAD 与 L1 NZ 分 tile Fixpipe、S0 strided MTE2 和一代预取、S1(j+1) 与 S7(j) 重叠、S3 全块 MMAD 与分 tile Fixpipe 已逐次进入同一个 MIX kernel，逐版完成构建和目标设备验证。源码 checkpoint `9ad35cec` 对应 S3 wheel SHA256 `59a045f344f26e25dbd79fb36734b0986440b7cd3e47efa0a467e298f2ce4810`，固定八项 ATK `8/8` 通过。S7 Broadcast 实验的八项 Python FP64 诊断和 msprof 显示完整调用无可靠收益，源码已撤回。S3/S8a 提前与 S2 求逆重叠的 wheel SHA256 为 `77e07380c3986bd7673030baf9e8e7e39e855f2347097b039e125f97`；定长与三段变长八项 Python FP64 诊断均无非有限值，误差逐项未变。最新整块投影 wheel SHA256 `f11728cf88142bf4075e4aabceb9b0c57c567927a601af108d8286dc13da6bf6` 的八项 BF16 输出与前述 FP64 对照 wheel 逐位一致；八项 C32 均一条、C64 均三条 kernel，完整调用比值为 dense `2.797/2.830/2.261/2.323`、varlen `2.098/2.058/1.844/1.883`，仍全部未达 `≤0.5`。用户已要求后续精度迭代使用 Python 脚本，不继续跑 ATK；实测关键链、pipe 下界及 A5 调度对照见[结构瓶颈分析](structural-bottleneck-2026-12-02.md)。
