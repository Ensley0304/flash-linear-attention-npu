# FlashKdaFwdC32

A2/A3专用的完整C32 KDA推理前向。Prepare、递推和Finalize在一次MIX kernel中执行；不依赖正式KDA运行时，不调用C64后备。

- [Python与两段式ACLNN接口](docs/api.md)
- [流水、资源与调度设计](docs/design.md)

支持`B=1`、`BSND`、`H=4/8`、`K=V=128`、`T=1..131072`，包含原生尾块。q/k/v为BF16；raw g/beta/A_log/dt_bias为FP32，连续且同设备。可选FP32初态和末态均为`[Nseq,H,128,128]`，`state_v_first`选择KV或VK布局。内部保持BF16递推：初态先舍入BF16，真实末态快照上转FP32。返回12槽：attention、可选末态、十个None。

cu支持None或Host INT64严格递增边界`[0,...,T]`，允许任意正长度分段，Nseq由metadata推导。原dense/三段快路径保留；其它分段在一个MIX内依次复用dense尾块流水，增加逐序列同步成本。safe gate实际执行有限lower_bound `[-5,0)`。没有公开chunk_size或核数参数。Host读取真实平台资源；已验证默认20/40，24/48只完成编译与资源检查，真实24核性能待补。

```bash
# 初始化对应平台CANN和匹配的torch/torch_npu环境后构建独立实验wheel。
export FLA_NPU_DISABLE_PTH=1
FLA_NPU_SOC=ascend910_93 FLA_NPU_OPS=flash_kda_fwd_c32 \
  python scripts/build_wheel.py --experimental --build-args=-j8
# A2将FLA_NPU_SOC改为ascend910b。
```

```python
from fla_npu_experimental import flash_kda_fwd_c32  # 先于NPU初始化

attention, *unused = flash_kda_fwd_c32(
    q, k, v, g, beta, 128 ** -0.5,
    A_log=A_log, dt_bias=dt_bias, cu_seqlens=None,
)
```

实验wheel、vendor、launcher与正式包隔离，可与正式C64并存。状态扩展前的冻结版本已通过A2/A3各20项原FP64/mixed精度；其原八项完整NPU前向分别为C64的1.859–2.968×、1.879–2.935×。这些是历史attention-only结果，不能作为状态扩展版本的验收。小T及同步Python wall不保证1.8×。本次状态精度、接续与性能验证材料单独归档，不随本目录交付。

状态扩展版本已在A2 910B3验证40项闭式状态IO、19条ACL检查、两布局及H4/H8真实prefill→recurrent接续。48项原case508 mixed检查全部通过，模块与阈值保持不变；20项泛化中13项attention与旧已验输出逐位一致，7项受尾块修正影响的输出重新通过原CPU FP64/mixed。原八项三组完整NPU调用配对的attention-only最大回退4.20%，初末态IO增量最高2.51%，满足本轮5%容忍。同步Python wall有个别组回退超过5%，单独保留原始记录。A3本轮状态版本的独立编包和设备验证因公钥认证失败尚未完成；历史A3结果不作为本状态版本通过的证据。


源码参照现有 fused KDA，集中为四个职责头文件：

```text
op_kernel/
├── flash_kda_fwd_c32.cpp                 # 薄入口
├── flash_kda_fwd_c32_tiling_key.h        # SDK 模板注册
└── arch22/flash_kda_fwd_c32/
    ├── flash_kda_fwd_c32.h               # 配置与完整调度
    ├── flash_kda_fwd_c32_common.h        # Host/Kernel 契约、布局、同步和尾块地址
    ├── flash_kda_fwd_c32_matmul.h        # Cube 计算、搬运、槽位与事件
    └── flash_kda_fwd_c32_vec.h           # Prepare、Solve、Vector 修正
```

14 个专用策略、H4/H8两个常驻通用策略及两个保留串行控制集中在主控文件中，共用其余实现。Host直接引用common中的纯C++契约；不再保留独立的config/shared目录。早期W/U、CP等独立试验控制器及原始诊断资产不随算子交付。

本轮在真实A2 Ascend910B3V1、20AIC/40AIV、CANN9.2验证常驻通用流水。20项S00/S11的完整attention和FP32接口末态逐字节等PR底座；KV/VK、独立初末态、零seed/None、tail、slot wrap及owner复用另有248次真实端点回归和独立CPU回读。原FP64/case508 mixed阈值与BF16主状态精度未变。当前A3和真实24/48未上板，历史平台数据不替代本轮验证。

同卡原输入正反顺序warm2/repeat5，PR/上一最佳/常驻候选/C64完整前向共1600正式样本；C64每call的Prepare/H/Finalize先sum再median。新增通用8项S11相对PR改善12.59%–32.82%，原8项S11最大回退0.353%；20项S00/S11最差NPU回退为T33/S00的4.172%。短T仍可能慢于C64，S11也不是原8项统一1.8倍；同步API wall另列，不能把NPU倍率当wall倍率。完整逐case表、实际wheel/加载身份、原始msprof CSV及失败实验外置于交付报告`persistent-r1-final-report.md`，不以组件时间替代完整前向。
