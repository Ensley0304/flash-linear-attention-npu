# A3 C32 V2 开发状态

2026-12-01，基于 `267694ffd64201338d5dc186bde7f8996caef542`。本目录归档的是 V2 候选设计，不是已通过评审的运行时合同。`design.md` 中“此次仅写设计”的表述描述原稿状态；本分支已经增加独立的 Arch22 代码候选。

## 已落地代码

- `op_kernel/arch22/chunk_kda_fwd_32_layout.h`：将 [S0 数值修订](design-errata.md)后的 GM/L1/UB/L0C 地址和代际映射写为可共享常量，并通过静态断言检查静态区间。
- `op_kernel/arch22/chunk_kda_fwd_32_inverse.h`：单 AIV 32 阶单位下三角前代。输入为列主序 `-L`、初始化为单位阵的 FP32 输出；它只负责 S2 的求逆步骤。调用者必须准备输入、管理物理地址、完成 DMA 和单 owner 通知。
- `op_kernel/arch22/chunk_kda_fwd_32_factors.h`：S0 中按通道居中的六张 BF16 因子构造。输入是已在 FP32 完成归一化的 Q/K 和自然对数域的 gate 前缀；它尚不负责原始输入读取、归一化、gate 激活、beta/gamma 或 GM 交接。Q/K 保留 FP32 至因子输出的最终 BF16 cast，避免额外舍入。
- `op_kernel/arch22/chunk_kda_fwd_32_norm.h`：S0 的 16×128 BF16 Q/K 逐行 L2 归一化到 FP32 子步骤；不作中间 BF16 cast。完整 gate、beta 和异步缓冲交接仍待实现。
- `tests/compile/chunk_kda_fwd_c32_a3_{inverse,factors,norm}_probe.cpp`：仅用于目标 CCEC 编译的独立探针，不注册也不启动。
- `tests/test_chunk_kda_fwd_c32_a3_inverse_math.py`：标准库 Gauss-Jordan 逆矩阵与残差比较，验证上述前代的数学顺序。
- `tests/test_chunk_kda_fwd_c32_a3_gate_math.py`：检查强衰减边界和居中按通道 score 因子的因式分解。

这些头文件尚未包含到 `chunk_kda_fwd_fused.cpp`，A3 host 也继续明确拒绝 C32。它们不是可运行热路径，不能据此声称构建、精度、同步或性能通过。

## 主线重新核对后的实现门禁

1. `ChunkKdaFwdFused` 的 op definition 仅注册 `ascend950`；kernel 仅在 `__NPU_ARCH__ == 3510` 调用 A5 实现。A3 要独立的 kernel、tiling 和注册，不能只改路由条件。
2. `aclnnChunkKdaFwdV2` 的 C32 分支在 `RunChunkKdaFwd32Fused` 对非 DAV_3510 显式报错。C64 V2 分支由 `ChunkKdaFwdPrepare -> ChunkFwdH -> ChunkKdaFwdFinalize` 组成，允许按 output mode 产出 `w/u/v_new/h` 等中间结果。C32 路由拒绝保存值，不能替换依赖这些中间结果的 CP 边界；CP 路径保持原样。
3. A3 现有 Prepare 的 Arch22 `LeafInverse32` 已使用 `Brcb` 和 `MulAddDst` 完成两张独立 32 阶前代；本候选借用其 API 模式，并已在 Ascend910_9362 服务器使用 CANN 9.3.0.P009 的 `ccec --cce-aicore-arch=dav-c220-vec -std=c++17` 分别编译逆矩阵、S0 因子和 S0 归一化探针。但尚无探针运行、精度或真实耗时证据。A5 的 RegBase `vec_tril_inv1/2` 不是 Arch22 可直接复用实现。
   [Brcb 官方 API](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0089.html) 的 32B 起址及 repeat 参数与此候选一致；目标安装 CANN 版本仍需在 A3 上核对。
4. 设计中的独立 `exp(-G_i)` 对允许的强衰减 gate 会溢出：若每步为 -5，C32 末端 `-G=160`，超过 FP32 `exp` 的有限范围。已补充[按通道居中的 S0/S1 修订](design-errata.md)与 180 KiB GM record、200 KiB L1、180 KiB UB 候选预算；还必须验证 S1 上三角 tile 不计算、与 C64/CPU 标杆的 BF16 舍入差异及真实性能。
5. 仓内 Arch22 `chunk_kda_fwd_finalize_cube.h::StoreOutput` 已使用 `FixpipeParamsV220` 的 `dstStride` 支持 head-major/sequence-major 输出；仓内 Arch22 `solve_tri_cube.h` 已使用 `cmatrixInitVal=false` 累加。但本候选的 L0C `E + A@Y` 组合、具体输出 stride、200 KiB L1/180 KiB UB、事件编号与最坏交错仍只做了静态预算。已取得目标编译资源，仅三个局部探针通过，原预算不得标为可用峰值。
6. 从旧参考提交 `b517e2cd` 到当前主线，A5 C32 改了 BSND 输出寻址和 beta FP32 保留位置，并将一个 block 限定为一个 task；旧快照不能继续作为逐行代码基准。Arch22 C32 必须按当前实际输出 stride 和 beta 舍入边界重新验证。

## 下一闭环

先按修订的 S0 数值与真实输入布局定点实现，并在 A3 上编译、验证输出与现有 CPU 标杆一致；再逐 stage 开发 S1/S2 等。完整路线保留现有 C64 V2 三段式及 CP 调用。四个 H/T case 的 2×目标仍未实测。
