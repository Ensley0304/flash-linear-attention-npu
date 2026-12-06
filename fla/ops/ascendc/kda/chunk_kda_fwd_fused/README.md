# chunk_kda_fwd_fused

KDA 前向 chunk32 单 kernel 融合L0，包含既有Ascend950路径和A3固定模型路径。由
`aclnnChunkKdaFwdV2` 在 `chunk_size=32` 场景下路由调用（`l0op::KdaChunkForwardFused`），
不对最终用户直接暴露 aclnn 入口。

## 功能

在一次kernel内完成核内q/k norm、gate/beta、Prepare、H递推和attention输出。原A5实现保持；A3新增七个独立编译的内部原生配置，由本L0按严格条件选择。公开Python、Stable和ACLNN签名及返回槽位不变。

## 输入

q/k/v为BF16；g/beta在A3目标为FP32，A5沿用原FP32/BF16能力。a_log、dt_bias及可选状态为FP32。cu为host ValueDepend INT64元数据。完整参数见[API](docs/api.md)。

## 支持范围

- A5为DAV_3510，下节保留其既有能力。
- A3为DAV_2201固定模型：B1 BSND，H=HV=4或8，K=V128，T=16384或131072，cu缺省或[0,T/8,3T/8,T]，FP32 g/beta。父L2继续校验全部原chunk32约束。
- 新原生配置进一步要求零初态、不导出末态、原scale=1/sqrt128和lower_bound=-5，以及内部TND连续原始输入。条件不满足时沿既有Fused路径处理；设置KDA_A3_C32_NATIVE=0可关闭新选择。

## 属性

chunk_size32、q/k L2 norm、beta sigmoid、safe gate及exp2 gate。epsilon固定1e-6；其它约束和旧路径行为保持，原生内部配置没有新增用户属性。

## 已知限制

直调八模型已通过原CPU FP64/mixed及完整性能验收；新的标准OPP/公开路由仍在设备验收，不能用直调对象SHA冒称新包装已通过。FP32辅助末态原strict失败单列，新原生路径不承接非零初态、末态或中间量导出。B4失败配置没有路由。

## A5既有能力契约

## 能力契约

- 平台：本节描述Ascend950（DAV_3510）的既有实现。
- dtype：q/k/v、attn_out 为 BF16；g/beta 为 FP32 或 BF16（两者同型，由路由侧统一）；
  a_log/dt_bias/initial_state/final_state 为 FP32。
- 形状：q/k 头连续 [H,T,K]，v [HV,T,V]，g [HV,T,K]，beta [HV,T]；K=V=128；
  HV % H == 0；a_log [HV_real] 且 HV % HV_real == 0；T > 0 任意（尾块核内钳制）。
- 布局：dense 由路由侧统一转置到头连续后传入；varlen 支持 BSND（`B=1`）、
  BNSD（`B=1`）、TND、NTD，经 cu_seqlens（int64，host ValueDepend 进 tiling）驱动，（int64，host ValueDepend 进 tiling）驱动，
  序列数 1..1024，允许空序列。
- 语义固定：chunk_size=32、核内 q/k L2 归一（epsilon 固定 1e-6，由 tiling 写入）、
  核内 beta sigmoid、safe_gate（lower_bound 经 sigmoid 下界）、exp2 gate。
- 状态：可选 initial_state / final_state（FP32，[任务头数,128,128] 拍平视图，
  varlen 时任务头 = 序列数 × HV）。

## 输出

| 输出 | dtype | 说明 |
| --- | --- | --- |
| attn_out | BF16 | 头连续 [HV,T,V]（路由侧负责转置回公开布局） |
| final_state | FP32，可选 | 缺省时按"未请求"处理，kernel 不写 |

不提供 gk/Aqk/Akk/w/u/qg/kg/v_new/h 等中间量导出；V2 的反向保存值出口
（q_hat/k_hat/q_rstd/k_rstd/beta_eff）在本算子无意义，路由侧显式拒绝。

## 源码位置

- `op_host/chunk_kda_fwd_fused_def.cpp`：窄接口原型（默认 TilingKey）。
- `op_host/chunk_kda_fwd_fused_tiling.cpp`：契约校验与 TilingData 填充。
- `op_host/op_api/chunk_kda_fwd_fused.cpp`：`l0op::KdaChunkForwardFused`
  （A5保留Exp(a_log)预处理；A3直接接收raw a_log，cu_seqlens转tensor后发射）。
- `op_kernel/chunk_kda_fwd_fused.cpp`：薄入口；实现位于
  `op_kernel/arch35/chunk_kda_fwd_fused/`（AIC/AIV 双角色单 kernel）。

调用链：`aclnnChunkKdaFwdV2`（chunk_size=32 分支，见
`fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd.cpp`）
→ `l0op::KdaChunkForwardFused` → `ChunkKdaFwdFused`。

A3原生选择为同一公开链路→TryKdaChunkForwardNative→七个内部KdaC32配置之一。共享plan/host处理器在op_host/native，数学继续复用op_kernel/arch22下已验源码；详见[设计](docs/design.md)。

H8 dense现采用已验双V64 CubeCorr，16 state AIC、4 score AIC、40 S0 AIV共享每head/chunk一次因子；用户workspace 14,969,856bytes。七配置原八模型已完成正常公开链路原CPU FP64/mixed与完整C64/G5正反计时，具体范围见仓库docs/kda-c32-autonomous/PUBLIC-H8-B2-PERFORMANCE.md；三种子ATK/MSS及其它属性回退尚未全部验收。
