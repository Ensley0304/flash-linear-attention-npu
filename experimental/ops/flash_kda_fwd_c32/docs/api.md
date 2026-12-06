# FlashKdaFwdC32：experimental C32 KDA完整前向接口契约

2026年12月6日。**状态：用户已确认接口；S1/S2已独立接纳，S3迁移开发中，尚未声明新入口设备验收。**

本文件为用户确认的唯一接口契约归档，S3实现/验收状态见validation.md。

## 1. 命名与目录

用户已确认命名为 `flash_kda_fwd_c32`，各层统一使用以下名称：

| 层级 | 名称 / 位置 |
| --- | --- |
| 算子目录 / 构建名 | `experimental/ops/flash_kda_fwd_c32/` / `flash_kda_fwd_c32` |
| 对外算子名 / 公共CANN OpType | `FlashKdaFwdC32` |
| Python主要入口 | `fla_npu_experimental.flash_kda_fwd_c32` |
| 共用导入入口的便捷别名 | `fla_npu.ops.ascendc.flash_kda_fwd_c32`、`npu_flash_kda_fwd_c32`；由实验包导出机制提供，仍装载实验实现 |
| 实验dispatcher名称 | `npu_flash_kda_fwd_c32`；使用实验包当前选中的namespace |
| ACLNN第一段 | `aclnnFlashKdaFwdC32GetWorkspaceSize` |
| ACLNN第二段 | `aclnnFlashKdaFwdC32` |
| ACLNN公开头文件 | `op_host/op_api/aclnn_flash_kda_fwd_c32.h` |

`C32`表示本算子的固定分块语义，**不是一个客户可配置的参数**。名称不加入核数、性能倍率、H4/H8或A2/A3后缀：这些属于支持范围和内部调度，不成为客户的选路责任。

截至本次只读检查，指定main的 `experimental/ops` 只有 `fused_recurrent_rwkv8`，新名称没有与该目录现有算子冲突。上游快照为 `1f812bb7fff4df607f944f65ee50fb4d66d1f6fb`。这是命名依据，不是已在上游创建目录的声明。

## 2. 用户要求与首版能力边界

### 2.1 本次确定的硬约束

1. 新算子位于 `experimental/ops/`，使用实验包、实验vendor和实验launcher。
2. 仅支持A2/A3；不向A5/A6或其它架构分发。
3. query/key/value的head数必须相等，且 **H只能为4或8**；不支持GQA/GVA扩展。
4. **内部始终C32**，Python、dispatcher、ACLNN和公开OpDef属性均无 `chunk_size` / `chunkSize`。
5. **不得调用C64作为后备**。不支持的请求明确拒绝，或在后续完成独立验收后走同语义的C32后备。
6. 本轮不改旧 `chunk_kda_fwd` 的签名、默认路由、C64实现和原八项对象；新旧入口独立存在。

这里的“不接受C64”指不提供chunk64算法，不是禁止使用CPU FP64标杆。精度验收仍使用原CPU FP64参考和原mixed比较器。

### 2.2 首版按已有验证能力收口的范围

以下是**保守的首版接口设计选择**，不是用户额外提出的通用能力要求，也不是声称当前迁移已经实现：

| 项目 | 首版契约 |
| --- | --- |
| 任务 | 完整KDA推理前向：含Prepare、state递推和最终attention输出 |
| batch / layout | `B=1`，公开layout先固定为 `BSND`；内部可将其视图变为TND |
| 通道 | `K=V=128` |
| q/k/v | BF16、ND、连续、同一NPU设备 |
| g/beta | FP32、ND、连续、同设备；传入未激活的raw值 |
| A_log / dt_bias | FP32、ND、连续、同设备；首版两者必须提供 |
| 初态 / 状态导出 | 仅逻辑零初态、attention-only；`initial_state=None`、`output_final_state=False` |
| 训练保存值 | 不导出，不提供反向支持 |
| scale / lower_bound / epsilon | 固定到既有模型口径：`128**-0.5`、`-5.0`、`1e-6` |
| norm / beta / gate | 核内Q/K L2 norm、beta sigmoid、safe gate；不接受预先激活后冒充raw输入 |
| T目标 | `1 <= T <= 131072`，不要求客户按32补齐；以T泛化最终验收的C32范围为迁移底座 |

首版不承诺FP32主状态的精度，也不把历史诊断导出的BF16状态上转FP32后称作FP32状态接口。此前辅助FP32末态strict比较失败仍然保留，不能借新算子名称把它写成通过。

**T泛化和20/40 CorePlan已经独立接纳，新入口迁移在途。** 上表的T范围是交付目标，发布支持声明必须等T阶段和实验迁移各自完成验收。A2/A3是目标平台范围；A3既有结果不能代替A2新入口的实测。

### 2.3 变长范围与C64禁用的关系

先迁移目前快路径已经具备的序列模型，不借接口文档扩大它的能力：

- `cu_seqlens=None`：单序列定长。
- `cu_seqlens=[0,T]`：单序列的显式写法，语义与定长一致。
- 三段变长：`cu=[0,t1,t2,T]`，`0<t1<t2<T`，且以内部C32块数计，最后一段不短于前两段之和：

  ```text
  ceil(t1/32) + ceil((t2-t1)/32) <= ceil((T-t2)/32)
  ```

  这是当前长/短流调度的实现约束，不是KDA的数学限制；原 `cu=[0,T/8,3T/8,T]` 八项属于这个范围。

- 该三段模型中，总T或某段不足32对齐，必须使用已验的 **C32原生尾块**。不向下取整，不丢token，不把序列连接起来跨界递推。
- 其它合法cu（例如两段、四段以上、含空序列、最后一段不够长）**首版新入口明确报“不支持的C32序列组织”**，不退C64，也不把它叫非法KDA数学输入。

如果领导/客户要求新入口完整接受旧接口的所有合法cu，应增加独立的通用C32后备作为后续功能项；在该后备完成前，不能声明“任意cu已支持”。当前T泛化为旧入口保留的C64兼容后备不能搬到这里。

## 3. Python公开签名

为尽量保留此前调用方式，保留旧接口参数名称、前六个位置参数、keyword-only边界和12槽返回顺序；**唯一删除的分块选择参数是 `chunk_size`**。首版只接受的固定开关，在签名中用其合法值作默认值。

以下是拟定签名，不是已可导入的实现：

```python
from fla_npu_experimental import flash_kda_fwd_c32

def flash_kda_fwd_c32(
    q,
    k,
    v,
    g,
    beta,
    scale,
    *,
    layout="BSND",
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    chunk_indices=None,
    safe_gate=True,
    lower_bound=None,
    use_gate_in_kernel=True,
    A_log=None,
    dt_bias=None,
    disable_recompute=False,
    return_intermediate_states=False,
    state_v_first=False,
    epsilon=1e-6,
    use_qk_l2norm_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    allow_neg_eigval=False,
    use_exp2=True,
    q_hat_out=None,
    k_hat_out=None,
    q_rstd_out=None,
    k_rstd_out=None,
    beta_eff_out=None,
):
    ...
```

`npu_flash_kda_fwd_c32`若作为便捷别名导出，必须与此函数同签名、同返回、同验证，不能建立另一套默认策略。

本签名有意保留旧接口中的固定/暂不支持参数，使旧调用能逐项迁移且错误清楚。**保留参数不等于支持其非默认功能**；不合规取值在Python调用发起前拒绝，ACLNN也独立校验对应能力。

### 3.1 输入张量

令 `T` 为总token数、`H∈{4,8}`，无独立的H参数，从descriptor读取：

| Python名 | 必选性 | shape | dtype | 语义 |
| --- | --- | --- | --- | --- |
| q | 必选 | `[1,T,H,128]` | BF16 | raw query；算子内归一化 |
| k | 必选 | `[1,T,H,128]` | BF16 | raw key；算子内归一化 |
| v | 必选 | `[1,T,H,128]` | BF16 | raw value |
| g | 必选 | `[1,T,H,128]` | FP32 | safe gate的raw输入，不是prefix或已取exp的衰减 |
| beta | 必选 | `[1,T,H]` | FP32 | raw beta logit，算子内sigmoid |
| A_log | 必选；签名保留None便于报错 | `[H]` | FP32 | 每head的gate参数 |
| dt_bias | 首版必选；签名保留None便于报错 | `[H*128]` | FP32 | `dt_bias[h*128+d]`，逐K通道广播 |

数据张量全部同一NPU、ND连续；不自动把CPU数据传到NPU，不接受隐式dtype转换，不自动把不连续数据复制后当作“单kernel性能”。后续若增加连续化适配，需在接口和完整性能口径中同时登记。

`A_log=None`或`dt_bias=None`首版明确报缺失。虽然旧通用C32分支曾有dt缺省补零语义，但当前A3快路径入口实际要求提供dt_bias；新算子先不把补零launch、缓存寿命和新属性组合隐藏进迁移。本设计将这一差异显式列入兼容表。

### 3.2 metadata

| 参数 | 默认 | 允许形式及约束 |
| --- | --- | --- |
| layout | `"BSND"` | 首版仅该值；rank4、B1 |
| cu_seqlens | None | Host整数列表/元组，或CPU连续rank1 INT64 Tensor；仅接受§2.3范围；不隐式D2H读取NPU metadata |
| chunk_indices | None | 如不传，内部由cu和固定32推导；如传，必须是Host整数序列/CPU rank1 INT64 Tensor，且逐项等于canonical顺序 |

canonical chunk_indices是展平的 `(seq_id, local_chunk_id)` 对，sequence-major，每段有 `ceil(length/32)` 个块。例：`cu=[0,32,64,160]`对应：

```text
[0,0, 1,0, 2,0, 2,1, 2,2]
```

cu必须从0开始、以T结束、严格递增、各项为可表示的INT64整数。首版不接受空段。`chunk_indices`没有cu时只接受None，不给定长虚构一个外部任务序。

metadata由Python归一化为Host整数信息，再传ACLNN的 `aclIntArray`；不得在Python、ACLNN、tiling三处各写不同的合法性规则。

### 3.3 标量、开关与当前合法值

| 参数 | Python默认 / 归一化 | 首版仅接受 | 不合规行为 |
| --- | --- | --- | --- |
| scale | 必传float | 转为FP32后等于 `float32(128**-0.5)` | 明确报错，不忽略，也不偷偷换C64 |
| safe_gate | True | True | False拒绝 |
| lower_bound | None归一为-5.0 | -5.0 | 其它值拒绝 |
| use_gate_in_kernel | True | True | False拒绝 |
| epsilon | 1e-6；None按旧习惯归一为1e-6 | 1e-6 | 其它值拒绝 |
| use_qk_l2norm_in_kernel | True | True | False拒绝 |
| use_beta_sigmoid_in_kernel | True | True | False拒绝 |
| allow_neg_eigval | False | False | True拒绝 |
| use_exp2 | True | True | False拒绝；这是继承的公开语义开关，内部等价natural-exp实现不要求所有指令都名为Exp2 |
| initial_state | None | None | 非None拒绝，不修改传入张量 |
| output_final_state | False | False | True拒绝 |
| disable_recompute | False | False | True拒绝，不提供反向保存值 |
| return_intermediate_states | False | False | True拒绝 |
| state_v_first | False | False | True拒绝，首版不提供state方向适配 |
| q_hat_out / k_hat_out / q_rstd_out / k_rstd_out / beta_eff_out | None | 全部None | 任一非None拒绝，不写入其storage |

所有标量必须类型可接受且有限；不接受NaN/Inf代替scale/lower_bound/epsilon。bool参数按明确的bool契约验证，不把任意非空对象解释成True。

scale固定不是KDA数学要求，而是当前内核的已验数值能力。保留参数是为了让旧调用的缩放意图能被检查；本轮不新增任意scale计算。

### 3.4 返回值：保持旧12槽

```text
(
    attn_out, final_state, gk, Aqk, Akk,
    w, u, qg, kg, v_new, h, initial_state
)
```

| 索引 | 名称 | 首版实际值 |
| --- | --- | --- |
| 0 | attn_out | `[1,T,H,128]` BF16、ND连续，新分配输出 |
| 1 | final_state | None |
| 2 | gk | None |
| 3 | Aqk | None |
| 4 | Akk | None |
| 5 | w | None |
| 6 | u | None |
| 7 | qg | None |
| 8 | kg | None |
| 9 | v_new | None |
| 10 | h | None |
| 11 | initial_state | None；保留原参数透传槽，但本版本输入只允许None |

中间量在kernel内部可能存在，但不是可访问的返回值。不能用临时workspace地址或1元素占位tensor冒充这些输出。

不修改q/k/v/g/beta/A_log/dt_bias，不与输入storage别名。Python没有额外的out参数。仅前向推理，不注册可训练的反向；首版任一数据输入 `requires_grad=True` 时Python明确报RuntimeError，不静默返回错误梯度。ACLNN本身没有autograd标记，其调用方负责遵守前向接口边界。

## 4. Python调用示例

以下示例在实现后使用；本轮未创建这些符号：

```python
# 独立实验环境：按experimental README先启用匹配的实验vendor；
# 需要时在初始化NPU前先导入实验包。
from fla_npu_experimental import flash_kda_fwd_c32

result = flash_kda_fwd_c32(
    q, k, v, g, beta, 128 ** -0.5,
    A_log=A_log,
    dt_bias=dt_bias,
)
attn_out = result[0]
assert len(result) == 12
assert all(x is None for x in result[1:])

# 原三段varlen；当T=8192时cu=(0,1024,3072,8192)。
var_result = flash_kda_fwd_c32(
    q, k, v, g, beta, 128 ** -0.5,
    A_log=A_log,
    dt_bias=dt_bias,
    cu_seqlens=(0, T // 8, 3 * T // 8, T),
)
```

旧调用中的 `chunk_size=32` **删除即可，不换成另一个参数**。传 `chunk_size=32/64` 都是未知keyword，应产生TypeError。原第七个位置参数若是32/64，也因keyword-only边界产生TypeError。

## 5. ACLNN完整两段式接口

### 5.1 第一段：GetWorkspaceSize

为与此前L2签名和可选槽位逐项对照，新ACLNN保留原参数顺序及可选tensor位置，删除 `chunkSize`，使用独立符号。**保留的非支持输入/输出必须为空或取固定合法值，不能只在Python拒绝而ACLNN直调接受。**

以下为拟定的完整声明：

```cpp
#include "aclnn/aclnn_base.h"

extern "C" {

aclnnStatus aclnnFlashKdaFwdC32GetWorkspaceSize(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *g,
    const aclTensor *beta,
    const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional,
    const aclTensor *initialStateOptional,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    const char *layout,
    double scale,
    bool safeGate,
    double lowerBound,
    bool useGateInKernel,
    bool stateVFirst,
    double epsilon,
    bool useQkL2normInKernel,
    bool useBetaSigmoidInKernel,
    bool allowNegEigval,
    bool useExp2,
    const aclTensor *attnOut,
    const aclTensor *finalStateOut,
    const aclTensor *gkOut,
    const aclTensor *aqkOut,
    const aclTensor *akkOut,
    const aclTensor *wOut,
    const aclTensor *uOut,
    const aclTensor *qgOut,
    const aclTensor *kgOut,
    const aclTensor *vNewOut,
    const aclTensor *hOut,
    const aclTensor *qHatOut,
    const aclTensor *kHatOut,
    const aclTensor *qRstdOut,
    const aclTensor *kRstdOut,
    const aclTensor *betaEffOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnFlashKdaFwdC32(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

}
```

使用 `const aclTensor *` 标注输出沿用原KDA L2 API风格：descriptor本身不修改，**其指向的device storage会被写入**。不因为const而把它误解成只读payload。导出可见性宏按实际CANN构建头文件接入，不在此假定某个宏由所有版本自动提供。

### 5.2 ACLNN输入、输出和属性约束

| ACLNN名 | 与Python的映射 / 首版要求 |
| --- | --- |
| q/k/v/g/beta | 与§3.1完全相同的公开BSND shape、dtype、设备和连续性 |
| aLogOptional | 对应A_log；虽沿旧形参名带Optional，首版非空且FP32 `[H]` |
| dtBiasOptional | 对应dt_bias；首版非空且FP32 `[H*128]` |
| initialStateOptional | 必须nullptr |
| cuSeqlensOptional | nullptr或Host aclIntArray，内容满足§2.3 |
| chunkIndicesOptional | nullptr时内部推导；非空时必须与固定32的canonical信息完全一致 |
| layout | 非空C字符串，首版只接受 `"BSND"` |
| scale / lowerBound / epsilon | 同§3.3；double用于ABI传参，内核只执行已验FP32口径；禁止静默丢弃不等价值 |
| safeGate / useGateInKernel / useQkL2normInKernel / useBetaSigmoidInKernel / useExp2 | 全部true |
| stateVFirst / allowNegEigval | 全部false |
| attnOut | 非空，BF16、ND连续、`[1,T,H,128]`，调用方分配device storage，与输入和workspace不重叠 |
| finalStateOut / gkOut / aqkOut / akkOut / wOut / uOut / qgOut / kgOut / vNewOut / hOut | 首版全部nullptr |
| qHatOut / kHatOut / qRstdOut / kRstdOut / betaEffOut | 首版全部nullptr |
| workspaceSize / executor | 必须为有效Host输出指针 |

`output_final_state`在ACLNN中由 `finalStateOut!=nullptr` 表达；首版非空即拒绝。Python的 `disable_recompute/return_intermediate_states` 属于输出可见性策略，不额外增加ACLNN bool，按对应非空输出指针校验。不能给了不支持输出却成功返回并留下未写storage。

### 5.3 第二段：Launch

- 第一段成功后获得所需workspace大小和executor，调用方在同设备分配足量workspace。
- 第二段传该executor、同设备stream和足量workspace；workspace与所有输入/输出不重叠。
- 对返回大小为0的情况按实际ACLNN协议处理；非零大小却传nullptr必须报错，不能把系统workspace漏算成0。
- 第二段在stream上异步提交；调用方在依赖其结果的Host操作前同步。张量、workspace、metadata对应的执行依赖必须活到实际执行完成，遵守所用CANN executor生命周期，不擅自假定跨调用或跨stream复用安全。
- 成功返回值为 `ACLNN_SUCCESS`；参数、平台、资源错误由第一段尽早拒绝，底层执行失败按实际ACLNN状态传播。

无论Python还是ACLNN直调，本算子都覆盖Prepare、递推和最终输出。workspace查询、shape读取和metadata组织不是把数学Prepare提前到计时外的理由。

## 6. Python、dispatcher与ACLNN如何一一对应

建议链路：

```text
fla_npu_experimental.flash_kda_fwd_c32
  → 实验wrapper校验、Host metadata归一化、分配attn_out
  → 实验Stable dispatcher: npu_flash_kda_fwd_c32
  → aclnnFlashKdaFwdC32GetWorkspaceSize / aclnnFlashKdaFwdC32
  → 实验L2检查 + 同一份C32计划选择与共享tiling
  → 实验内部whole/tail family
  → 完整C32前向
```

与原Stable适配层一致，dispatcher可保留旧schema顺序，删掉 `int chunk_size`，返回前11槽；Python再补第12个 `initial_state` 透传槽。`stream`是适配层内部参数，不向客户公开。

内部可将B1 BSND公开tensor变成TND视图，并构造必需的Host cu tensor；不能用“视图适配”名义在计时外执行norm、gate、inverse、Prepare或Finalize。L2与Host tiling共享同一能力判断，Python预检仅用于更好的错误信息，不成为唯一保护。

### 不得复用旧C64分发器来偷渡后备

新L2不能把不支持的请求转给原 `aclnnChunkKdaFwdV2`，再靠chunk参数/环境变量决定实际算法。旧函数中存在C64组合和其它平台路径；新入口必须有自己的封闭选择边界。

若需要复用数学helper，在experimental中收拢私有实现；不让实验包运行依赖正式vendor的KDA符号。保留旧正式实现作为回退资产供开发核对，**不等于新客户入口可以静默退回旧C64**。

## 7. 数学语义与精度口径

本算子接收raw输入。以一个head解释理想实数KDA语义，K行、V列表示state，忽略为高效分块增加的中间量名称：

```text
qhat_t = FP32(q_t) / sqrt(sum(FP32(q_t)^2) + epsilon)
khat_t = FP32(k_t) / sqrt(sum(FP32(k_t)^2) + epsilon)
b_t    = sigmoid(FP32(beta_t))
ell_t[d] = lower_bound * sigmoid(exp(A_log[h]) * (g_t[d] + dt_bias[h,d]))

Sbar_t   = diag(exp(ell_t)) @ S_(t-1)
deltaV_t = b_t * (v_t - khat_t^T @ Sbar_t)
S_t      = Sbar_t + khat_t @ deltaV_t^T
o_t      = scale * qhat_t^T @ S_t
S_start  = 0，且每条seq分别重置
```

实际高性能C32把这些计算组织为M/Ccorr/Y、Cube内state递推和片上输出；矩阵输入、gamma和state存在既有BF16断点，Cube累加与部分Vector步骤为FP32。上述实数公式不是承诺逐token FP32或与C64逐位相同。

- `use_exp2=True`沿用此前接口的gate解释；内部可用自然log prefix及等价Exp计算，不得把同一raw gate多乘/少乘ln2。
- 不增加近似state收敛阈值、时间CP、summary后缀跳算或按seed选路；此次是现有自主快路径迁移，不混入暂停CP路线的近似变量。
- 原模型attention仍按原CPU FP64/case508 mixed参数验收；NRMSE是诊断指标，不是拿来替换原mixed阈值的新标准。
- q/k/v BF16输入并不表示矩阵累加为BF16，也不表示最终结果无精度取舍。精度声明限定为已验的attention输出及支持属性范围。
- 数据有限性与极端值范围继承原标杆/用例；未对任意NaN/Inf数据定义额外的数值保证，不以Host遍历读取所有NPU数据作为常规校验。

## 8. 边界与错误行为

| 条件 | Python行为 | ACLNN行为 |
| --- | --- | --- |
| 传chunk_size keyword或额外第7个位置参数 | TypeError | ABI根本无此参数，不存在C64选择 |
| H不是4/8，或q/k/v head不一致 | 参数错误 | `ACLNN_ERR_PARAM_INVALID` |
| 不属于A2/A3，或资源/架构不兼容 | 明确平台错误 | 参数/平台错误，绝不改投A5/C64 |
| B≠1、K/V≠128、layout不支持 | 参数/能力错误 | `ACLNN_ERR_PARAM_INVALID` |
| T=0、负维、T>131072 | 首版明确拒绝 | `ACLNN_ERR_PARAM_INVALID` |
| T或段长不被32整除，但属于已验尾块范围 | C32尾块处理 | 同样C32尾块处理，不能只在Python补齐 |
| cu越界、起止不符、乱序、非整数 | 参数错误 | `ACLNN_ERR_PARAM_INVALID` |
| 其它合法但未支持的cu结构 | 明确“不支持的C32序列组织” | `ACLNN_ERR_PARAM_INVALID`并附具体约束，不能悄悄退C64 |
| g/beta dtype或shape错误、非ND/非连续、设备不一致 | 类型/参数错误 | `ACLNN_ERR_PARAM_INVALID` |
| 缺少必需tensor/Host输出指针 | 缺失参数错误 | `ACLNN_ERR_PARAM_NULLPTR` |
| 初态/末态/中间输出或非固定属性被请求 | 能力错误，launch前拒绝 | 同样拒绝，不忽略输出 |
| SDK/backend/package缺失、实际kernel不可用 | 明确装载/执行错误 | 传播实际CANN错误，不能伪造成功 |

Python具体错误类按参数类型使用TypeError/ValueError，设备或装载错误使用RuntimeError；每条错误包含算子名、参数名、实际值/shape以及允许范围。ACLNN沿用实际头文件中已存在的状态名和日志规范，不在文档中编造数值错误码。

同一不支持功能在Python和ACLNN都必须拒绝；不能只靠wrapper守住H=4/8、A2/A3、初态None和输出None。

## 9. 与此前Python接口的兼容差异

| 项目 | 原chunk_kda_fwd | 新flash_kda_fwd_c32 |
| --- | --- | --- |
| 入口 | 正式包原名称 | 独立experimental名称 |
| q/k/v/g/beta/scale | 前6位置参数 | 名称与顺序保留 |
| chunk_size | 公开32/64选择 | 删除，内部固定32 |
| 返回顺序 | 固定12槽 | 保留12槽，首版仅attention非None |
| 默认safe_gate/use_gate/norm/beta sigmoid | 通用接口默认False | 新专用接口默认True；显式False拒绝 |
| H/平台 | 原通用范围及平台分发 | 仅H4/H8、A2/A3 |
| layout/batch | 通用多layout及部分batch能力 | 首版BSND/B1 |
| scale/gate属性 | 某些原路径允许其它值 | 首版固定已验口径，显式校验 |
| dt_bias=None | 原通用C32语义曾补零；当前A3快路入口实际要求非空 | 首版统一明确要求非空，避免隐式补零计算 |
| 不支持native的合法请求 | 当前旧入口某些场景可能走C64组合 | 新入口不允许C64；只接受已验C32范围 |
| state/训练输出 | 原通用接口可提供部分功能 | 首版保留参数但拒绝请求；不借未过strict的state做支持声明 |

这是新专用算子，不宣称替换旧通用函数的全部能力。旧客户只在满足新契约时迁移；不能仅把旧函数名替换后认为任何属性都可照旧使用。

## 10. 实验包、平台与后续核数泛化

按指定main的experimental框架组织：

```text
experimental/ops/flash_kda_fwd_c32/
  CMakeLists.txt
  README.md
  docs/api.md                    # 本契约最终归档位置
  docs/design.md
  op_host/
    op_api/aclnn_flash_kda_fwd_c32.h/.cpp
    ...InferShape / shared tiling / OpDef...
  op_kernel/
    ...私有whole/tail family及公共数学helper...
  ...实验adapter与手动验证资产...
```

- 实验Python包为 `fla_npu_experimental`，dispatcher/vendor/launcher保持实验身份；共用Python导入别名不代表加载正式算子。
- 基础实验vendor沿用框架的 `fla_npu_experimental_transformer`。不覆盖正式wheel/OPP，不修改原C64符号。
- 公开CANN OpType、内部family名和ACLNN导出符号都检查冲突；若正式树已有 `KdaC32H4DenseShort` 等内部名，迁入实验时要改为实验私有唯一身份，不能因Python新命名就认为底层已隔离。
- 实验依赖闭合在experimental树内；可使用仓库构建允许的通用基础设施，但不在runtime调用正式KDA算子或私自依赖其未打包helper路径。
- 只注册A2/A3兼容配置（当前相应构建族为ascend910b/ascend910_93）；同时依据实际平台信息和已验资源检查，不靠字符串“Ascend910”宽匹配放行所有产品。
- 当前20/40是既有实现要求，不成为Python/ACLNN的公开参数。后续按已经整理的实际AIC/AIV与H/T方案，在Host内部选择20/40或24/48；新核数不改变本接口、不新增客户配比参数。
- 若某设备资源不足以运行已验计划，先明确拒绝/使用已验C32方案；不得用“接受A2/A3”掩盖常驻资源不足，也不默认所有24/48设备自动获得新性能。

## 11. 迁移与发布前验收清单

本轮按接口确认→原标杆绑定→设计→实现→测试推进，保留现有八项和T底座；下述结果须分别绑定实际证据。

1. **接口一致性**：Python签名、别名、dispatcher、ACLNN声明/实现、OpDef、InferShape和共享tiling逐参数核对；所有公开层无chunk选择，未知chunk keyword不能被kwargs吞掉。
2. **能力闭合**：Python和ACLNN直调分别验证H4/H8、A2/A3、固定标量、初态None/输出None、合法cu、尾块和unsupported拒绝；直接绕过Python不能进入C64或其它平台。
3. **完整迁移身份**：原八项所选数学、实际对象与输入/CPU收据冻结；若改名/包装导致codegen变化，在同机做旧/新控制，不用新名字声称对象与旧版相同。
4. **T完整性**：T泛化经协调验收后，继承其C32 whole/tail范围；8K、原16K/128K、短于流水深度、32边界两侧、各seq尾块都在新公开入口重验。没有generic C32后备时，对超出当前cu范围的请求做明确拒绝测试。
5. **精度**：原八项及继承T矩阵按原CPU FP64/mixed比较whole/head/seq首尾、NF=0，检查output/workspace canary与重复调用。原FP32辅助末态strict失败继续单列，不包装为新功能通过。
6. **完整性能**：A2/A3各自同机对完整C64作基准测量；使用C64只是测试对照，不能出现在新算子的实际调用窗口中。C64每call有序P/H/F先sum再median；C32记录未过滤全部任务、tail/适配开销、wall/setup/workspace，不跨平台拼倍率。
7. **实际装载**：证明加载的是实验wheel/launcher/vendor和新ACLNN符号；同进程与正式C64并存且不冲突。新算子调用期没有正规C64Prepare/H/Finalize等附加数学task。
8. **回退与恢复**：旧正式八项、独立环境与未采用候选保留；实验版本失败不破坏旧包。未完成性能或精度门禁时不提升新版本。

本契约已用于S3迁移实施；实现、实际包、设备精度/性能分别以对应交付回执为准，不能仅根据本API文档认定通过。

## 12. 核对来源

### 上游目录与框架

- [用户指定experimental/ops目录](https://github.com/flashserve/flash-linear-attention-npu/tree/1f812bb7fff4df607f944f65ee50fb4d66d1f6fb/experimental/ops)
- [该main快照的experimental说明](https://github.com/flashserve/flash-linear-attention-npu/blob/1f812bb7fff4df607f944f65ee50fb4d66d1f6fb/experimental/README.md)：独立打包、装载、目录发现和Python入口规则。
- [RWKV8接口参考](https://github.com/flashserve/flash-linear-attention-npu/blob/1f812bb7fff4df607f944f65ee50fb4d66d1f6fb/experimental/ops/fused_recurrent_rwkv8/docs/api.md)及[两段式ACLNN声明](https://github.com/flashserve/flash-linear-attention-npu/blob/1f812bb7fff4df607f944f65ee50fb4d66d1f6fb/experimental/ops/fused_recurrent_rwkv8/op_host/op_api/aclnn_fused_recurrent_rwkv8.h)。本算子复用框架方式，不复用RWKV8的数学/shape契约。

### 本地旧接口与当前快路径

- [旧Python入口](C:/Users/w00929470/Documents/ChatGPT/flan/kda-c32-autonomous-a3/torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py:1406)
- [原KDA ACLNN V2头文件](C:/Users/w00929470/Documents/ChatGPT/flan/kda-c32-autonomous-a3/fla/ops/ascendc/kda/chunk_kda_fwd/op_host/op_api/aclnn_chunk_kda_fwd_v2.h:49)
- [原Stable参数/输出映射](C:/Users/w00929470/Documents/ChatGPT/flan/kda-c32-autonomous-a3/torch_custom/fla_npu/csrc/src/stable_chunk_kda_fwd.cpp:59)
- [当前native选择范围与cu条件](C:/Users/w00929470/Documents/ChatGPT/flan/kda-c32-autonomous-a3/fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_host/native/chunk_kda_c32_plan.h:31)
- [当前native L2的scale、dtype、初态和状态导出guard](C:/Users/w00929470/Documents/ChatGPT/flan/kda-c32-autonomous-a3/fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_host/op_api/chunk_kda_c32_native.cpp:32)
- [当前native Host输入/shape/资源校验](C:/Users/w00929470/Documents/ChatGPT/flan/kda-c32-autonomous-a3/fla/ops/ascendc/kda/chunk_kda_fwd_fused/op_host/native/chunk_kda_c32_tiling_processor.h:12)
- [T泛化验收合同](C:/Users/w00929470/Documents/ChatGPT/flan/outputs/chunk-kda-c32-design/autonomous-t-generalization-20261206/task-and-acceptance.md)
- [实际核数与H/T自适应分工方案](C:/Users/w00929470/Documents/ChatGPT/flan/outputs/chunk-kda-c32-design/device-aware-core-plan-20261206/实际核数与HT自适应分工方案.md)

本地实现为只读在途快照，HEAD在检查时为 `cd80743eb822cf02328ded172bdbedf3f70641e8`，不据此认定T阶段或新接口已通过验收。具体读取文件与SHA另存来源清单。

Torch默认公开格式0（以及2/30/47的公开连续格式）采用同一无padding的连续存储；Python独立验证实际公开格式和连续性后，Stable以`TensorArg(meta,ND,false)/nd_out_tensor`仅构造ND descriptor。
这不进行format cast、连续化或数据复制；ACLNN直调仍仅接受ND descriptor。私有格式（例如29/FRACTAL_NZ）拒绝。v3短例暴露原包装误拒绝默认格式0，原失败日志完整保留，未作为实验算子精度/性能结果。

### 两段句柄与workspace约定

`executor`是不透明且只供本算子第二段使用的一次性准备结果。workspace实际分配及传入字节数均须至少为第一段返回的大小，
与全部输入/输出范围不相交，并处于同一NPU device。workspace参数校验失败时该准备结果未消费，调用方可更正后重试；
成功提交后句柄消费，须重新准备下一次调用。不可跨算子使用、调用SDK内部成员/通用执行器接口或在成功提交后再次复用。
这些约定不增加公开参数或核数控制；源码实现用每次调用独立的准备记录适配SDK cache-wrap协议。
