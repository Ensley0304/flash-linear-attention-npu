# 原始Y递推的Gamma矩阵驻留方案

本完整架构已实现，随后加入 packed Gamma 和统一 cu。V10 全八项 fresh 原 CPU FP64/
mixed attention、poison/finite通过；task-only正向完整倍率1.119–1.663，仍未到1.8。
辅助FP32末态strict失败单列。详 evidence/round-12-unified-eight-controls 与 RESUME。
默认G5未变；动态消费者新候选采用真实GM状态转移，独立见 NATIVE-DYNAMIC-DESIGN.md。

以下为原设计：消除已测rank流水中昂贵的W/U/B供给，保留原C32的Y计算，
把状态更新移到Cube/L1。原F-resident方案保留为另一选择，未实现不判失败。

## 数学与已完成可行性

```
D = Kplus H                  # 按原case开关决定是否BF16 bridge
Corr = BF16(beta * (V-D))
Y = BF16(M Corr)
O = BF16(Qplus H + A Y)
Hnext = BF16(diag(BF16(gamma)) H + Kres^T Y)
```

Gamma BF16量化以及状态Delta保持FP32是新数值路径，不宣称对G5逐bit。
`analyze_wu.py --variants gamma_diag,gamma_diag_dual`使用真实NPU因子和原CPU FP64/mixed：

| CPU实际因子场景 | 单Gamma NRMSE | dual Gamma NRMSE | 原mixed |
|---|---:|---:|---|
| H4短 | 0.00415668011 | 0.00413585989 | 两者过 |
| H4长 | 0.00429127851 | 0.00423407322 | 两者过 |
| 弱门控+非零初态 | 0.00610871557 | 0.00561615222 | 两者过 |

这些仅CPU可行性，H8和完整NPU仍须fresh检查；状态跨MMAD累加的FP32顺序也需实际验。
单Gamma优先，dual只作精度备选。原strict FP32辅助末态失败单列，模型export=false不改。

## producer完整流程

沿原P16/H4、P12/H8两AIV轮流owned Prepare。没有W/U/B或F生成：Cube只计算原score，
owner解三角M/A。原180KiB record中的State148..180KiB改存Gamma BF16对角矩阵；
每head四record及每slot1KiB metadata，总724KiB。consumer另有独立180KiB scratch。

初始化一次GM identity32KiB。每次owner Prepare完整因素后从GM读identity到StateUb0..32KiB，
Gamma仍在MetadataUb40..44KiB。两组64行用已有PrepareScaledState64<128>产生diagGamma到
WorkUb44..76KiB，再Cast BF16复用mask半区并MTE3写record148..180KiB。
rows临时32..34KiB。每个Cast/Mul只处理8192元素，避开显式repeat>255；MTE3真退休后发布GammaEpoch。
此后Solve可复用Work区。不能把mask假设为跨Prepare持久常量。

原PcPrepareOwnedFactors已发布FactorEpoch，允许consumer尽早做D/E。
新GammaEpoch用独立每(head,slot)128B段；不能拿自动写两lane的FactorEpoch编码成不同阶段。
SolveEpoch仍在M/A MTE3真退休后发布。Gamma在Prepare返回前产生，可与Cube当前score重叠。
peer未来lease阻塞前预发score token的协议保持，当前owner Solve不能依赖future lease结束。
g4_order=2若存在，须先完成PcG4FinishPending再发布可读投影，不能直接搬仅覆盖dense order0/1的循环。

## consumer驻L1

L1=144KiB：Kplus0..8、Qplus8..16、Kres16..24、M24..26、A26..28，
Corr32..40、Y40..48、Gamma48..80、H0=80..112、H1=112..144。
L0A64KiB：K0..8、Q8..16、KresT16..24、M24..26、A26..28、Gamma32..64。
L0B56KiB：H0..32、Corr32..40、Y40..48。旧H只加载一次供D/E/Gamma共享，Y供Delta/O共享。
L0C128KiB：E/O0..16、D/Y32..48、新态64..128。

每chunk的全部闭环：Factor-ready→D并通知Vector→E→Gamma-ready/diag×H→
Solve-ready和Corr-ready→M×Corr→BF16 Fix到L1 Y→KresT×Y累加新态→
BF16 Fix新H到另一代L1→A×Y累加E并Fix输出。没有逐chunk GM状态或Vector gamma×H。

Vector只读原beta、V和D，按原FP32/BF16 D bridge做Corr并发布；注意16行×128列的strided V读取。
初态一次经过独立GM暂存；可选末态只在末chunk额外BF16 Fix到GM，Vector转FP32导出。
H pingpong用FIX_MTE1；D/Y、E/O和state各自L0C free token；L0A/B下一轮覆盖要等最后MMAD读退休；
L1产品覆盖用MTE1_MTE2；FREE还需MTE2_S及Vector Corr-ready证明所有record读已完成。
事件预算先列出：TPipe预占3个M_MTE1，专用consumer再用1个；不照搬slots的5个再加state事件。
每个token必须seed/consume/retire/drain，不用“组件重叠”替代FULL正确性。

现有IssueY每16列Fix一次；已单独新增默认关闭的Y-full-fix候选验证m32、n64/128整块NZ Fix几何。
没有其完整精度通过结论前，可保留原分列Fix；这不妨碍已通过原语的m128状态Fix。
原语random/zero/basis各640job、每core32次复用、每job两次状态更新均已过K160/K128 FP64界、
RNE、poison/finite。它的fixture是CPU产生，仍不是完整Native前向或速度证据。

## 验收与范围

先min边界、H4/H8短原CPU/mixed及代表Task，再补长及三段cu。原始chunk流32对齐的cu目标
可在每个cu边界重置片上H；该分支实现和fresh验收之前保留原G5，不用dense结果外推。
所有准备和Y/H/O都在同一个raw14参MIX，禁止从CPU上传Gamma/M/A来冒充完整前向。
最终八项各>=1.8、原精度、真实C64全三task和、正确fallback及正式报告全部仍必需。

## Native original-Y resident FULL (round-08)

V2 full online Gamma/Y/state-L1 implementation passes H4/H8 short original FP64/mixed;
V3 H4 split64 is exact but no gain. V4 H8 full Y Fix is exact and fresh original
precision passes. Same-context guarded forward/reverse C64/C32=1.518..1.531x on H8
short dense, a single-row 1.5 milestone only. Full raw receipts and CSV in round-08;
archive SHA dcaaf939e6f7069b265c464d876f043ec8851d3e6fbc3a1efd6bdca1241b4dea.
V1's wrong D-scratch operand was hidden by zero initial H for one chunk; fixed inV2,
and that V1 result is not accepted. Diagnostics V5 show large factor/Gamma/solve/Corr
waits with little producer free-lease wait. Next variable: generate eight packed NZ
Gamma diagonal fractals with supported Gather; Scatter is unsupported on installed
SDK dav-c220 and was rejected before implementation. Eight-row1.8 remains active.
