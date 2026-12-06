# H8独立AV流水的完整退休诊断V2

V2 trace关闭重编对象逐字节等已测V1；原CPU FP64/mixed attention、poison/finite和strict V1输出/辅助态通过。真实双poison捕获窗口原±2秒PID守卫通过，60个实际角色均有完整正计数。诊断不是Task加速比。

| 角色 | 本地total中位ticks | 本地等待/工作比例中位 |
|---|---:|---|
| 4 score AIC |87803.5|Factor等待32.64%|
| 16 state AIC |73266|Factor7.98%，Gamma3.46%，Solve45.80%，Corr7.42%|
| 32 S0 AIV |87494|Free14.81%，score12.84%，Prepare51.95%，Solve19.98%|
| 8 Corr AIV |88202|实际Corr工作37.85%|

每个比例使用各自同核total分母，跨角色不能相加成硬下界、不能跨核时钟相减。长短消费流工作量不同，不能只据所有state中位total解释最长链。Prepare/Solve包含其真实退休DMA，其他部分不是纯计算。新的S0机会前看假设据此测试，不由这些计数外推收益。

同包冻结共享CuPair索引CPU九case/37328 job与CuSplit六case/37200 job及40 AV职责覆盖报告，仅为CPU索引/角色证明。全部编译输入、工具、原始诊断/守卫/CSV在包与manifest，原始包SHA256：`e9427b8fb9a279c2569148fe5bb8c4598dd5d6796499b518c00d24c5ce811997`。
