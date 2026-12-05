# 将完整 Y 计算保留在 Cube/L1

依据有效V4本核诊断：消费端Y join约37.18%，两次重复Gamma/Solve查询约9.79%；
生产端Vector约67.43%在等free槽。它们不能跨核相加推算速度，但支持优先消除消费往返。
V5先单独删除被ProductsReady支配的查询，保持原数学；本V6再相对V5只改变Y流水/舍入。
原8项1.8目标与正确fallback不变，H4 cu双流调度保留待完整实现，不判失败。

## 完整数值链

```
Mb  = BF16(M * beta[None, :])
Mbn = -Mb
Wn  = BF16(Mbn @ Kplus)
Ub  = BF16(Mb @ V)
Y   = BF16(Wn @ H + I32 @ Ub)
O   = BF16(Qplus @ H + A @ Y)
Hn  = BF16(diag(BF16(gamma)) @ H + Kres.T @ Y)
```

新增的是U的BF16舍入，必须先短/长/弱门控非零初态CPU可行性，再真实NPU原精度。
I32为FULL初始化时AIV生成的精确单位阵，不上传CPU产品。Cube将WnH累加器保留在L0C，
再以cmatrixInitVal=false叠加I32Ub，BF16 Fix到L1 Y。保留原Gamma、Delta和完整历史。
这不是组件加速推算，没有NPU通过或速度结论之前不采用。

## 在线producer与内存

四槽仍204KiB/head820KiB，原M/A不改；Mb68..70KiB、Mbn70..72KiB、rawV52..60KiB，
Wn180..188KiB，Ub188..196KiB（不再写未使用的FP32 U）。owner沿已验证矩阵beta路径
额外形成负矩阵，rawV/两个矩阵GM输出真退休后才发WU input，peer预发规则保持。
Cube在L1 ML1双bank存负矩阵、AL1双bank存正矩阵，分别生成Wn与Ub；这两个区域各4KiB，
与既有Kplus64..80KiB、Ccorr104..120KiB不重叠，producer L1仍200KiB。
WuProduct32<false>已有BF16-only Fix和全pipeline退休，不引入未知初值预载API。
ProductsReady仍只有Cube FIX_S之后发布。

公共identity区从32增至34KiB：前32KiB维持Gamma非对角零矩阵，后2KiB为I32。
group0/lane0在零矩阵DMA退休后重用UB生成I32，MTE3_S后参与原全局SyncAll。
workspace与原始pool_layout必须记录真实34KiB，不借未分配padding。

## 完整consumer

L1仍144KiB：Wn0..8、Q8..16、Kres16..24、永久I32 24..26、A26..28、
Ub32..40、Y40..48、Gamma48..80、H两代80..112/112..144KiB。
L0A64KiB：Wn0..8、Q8..16、Kres16..24、永久I32 24..26、A26..28、Gamma32..64。
L0B56KiB：H0..32、Ub32..40、Y40..48。L0C128KiB保留原E0..16、Y32..48、state64..128。

初始化将I32一次搬至永久L0A，并由MTE2_MTE1/MTE1_M保护。每chunk等待真实ProductsReady，
生成WnH/E/GammaH；不写D GM，也不发D-ready。读Kres/A/Ub后先闭合所有record MTE2读者，
发布原Free，再累加I32Ub并Fix Y到L1。原MTE1/MTE2与L1 Fix的双向排斥完整保留，
随后Delta/O、H本地Fix、输出和可选辅助态按原顺序退休。

消费AIV没有逐chunk Y任务：只负责初态、每cu边界零状态和可选FP32辅助态导出。
export=true时每seq先等原flag5、导出并MTE3_S退休，再生成下一seq零H并flag4；
export=false且varlen零初态时可预发两个相同零状态，Cube每边界仍收齐flag4。
初态非零且多seq仍由原私有wrapper拒绝；单seq非零不发生提前reset。
没有生产Record读者在AIV中，Free无需等不存在的Y-ready；其他producer/record读者仍须退休。

## 验证及门禁

builder要求M-beta/prune-ready/y-full/packed-Gamma，拒绝early/trace；V6首版为bands1，
V7单独扩展bands2的ProductsReady索引和Ub的128源stride，必须重新验证，不沿用V6精度。
审计实际正/负Mb、rawV、负W/Ub的BF16点积界、共享I32/零矩阵，以及真实Gamma。
先32、672及完整H4短原CPU FP64/mixed、poison/finite；原数学不同不要求strict V5。
可选末态旧strict依旧单列，原模型export=false。所有产品都在本次FULL内生成。
随后与已验V5同context Task-only完整C64配对，再验证长/三段cu和H8，最后fresh八项及正式集成。

## 已完成实测

round-17有效退休诊断与round-18完整V5/V6原始证据已经保存。
V5原精度/strict V3过但Task2032.860us无净益。V6全部32/672/16384原精度、实际产品审计过，
Task1777.340us，完整倍率1.342309；相对V5约12.6%下降，仍慢于V13，不采用。
V7 bands2已过32/672原精度与strict V6，完整模型与H8尚在实际runner中，恢复时先查状态。
下一项独立结构见GLOBAL-WU-DESIGN.md，完整实现已编译，尚无NPU结论。
