# 分段推测与逐位前缀修复（实验方案）

方案规则V2；进入03：改变时间轴分核、GM缓存与执行顺序。自主自审已通过，尚无性能结论。
接口、八项、FP64/原mixed及完整单launch目标继承 PROMPT，不变更 golden。

## 原理与正确性

不把 BF16 递推视作仿射。对每个原序列划分相邻 chunk 段，各段用零态推测执行同一真实
D→Ccorr→Y→Delta→state 递推，并写完整输出。保存每段第1/2/4/8/16/32/64/128/256
这9个稀疏位置的真实BF16 state checkpoint。第一段使用真实初态，因此其末态有效。按段序修复：从已正确的前段
末态重新执行当前段，覆盖前缀输出；当重算 state 与原推测 checkpoint 全部32768字节
相等，后续输入与状态完全相同，故已计算后缀逐位有效。没有匹配则重算到段末，保证
任意合法弱gate/极值/非零初态都保持正确，不采用固定前缀长度的近似。

条件为完整原始 bit pattern 相等，包含正负零；不使用浮点范数阈值。两个AIV各比较其
半态，AIC汇总两个结果并将统一停止决定发布给两AIV。此决定发生于当前state真MTE3
和输出真FIX完成之后。段末最终状态在checkpoint匹配时保留原推测末态，否则换为重算末态。

## 一次launch内的阶段

1. 全20MIX并行在线 Prepare：原始q/k/g/beta等产生真实三投影因子、M/A、metadata，
   按全T/head保存只读29KiB缓存。每MIX两AIV交替承担整chunk，另一个处理下一chunk，
   AIC执行真实S1。只有当前M/A和factor真DMA完成后才允许复用私有record ring。
2. 所有20MIX完成初始化/Prepare后参加全局barrier；各MIX执行其分段推测工作。
3. 全局barrier后，按原序列的段序进行修复波次；所有resident MIX都参与各次barrier，
   无效工作只跳过计算，不能提前退出。最大20AIC/40AIV，不超常驻容量。
4. 原模型仅写attention，额外诊断导出final-state；输出覆盖/有限性/poison与原规则一致。

阶段0+1+2+3都在同一个kernel内，禁止把Prepare或state上传放到最终计时之外。
多launch入口可诊断，但不作为完整性能结论。

## 资源和地址所有权

每个MIX沿用180KiB UB、200KiB L1、26/56KiB L0A/B、128KiB L0C；Prepare与递推
阶段先排空再重建TPipe，地址语义按阶段复用。S3—S8沿用当前 ConsumerL0Slots。
GM：每MIX私有四record Prepare ring，原字段/ready生命周期不变；全T只读factor缓存
`(chunk*H+head)*29KiB`；每分段一个180KiB递推scratch，私有推测末态/正确末态；
每分段 9*32KiB checkpoint；每MIX每AIV一条独立128B比较记录与统一决定。
真实分段/原序列边界由host冻结metadata提供，不在kernel搜索原始cu。
256chunk之后不尝试跳出，因此checkpoint空间固定；不改变正确性，仅可能降低收益。

初次checkpoint和重算有不同写者阶段，barrier分隔。修复输出仅由当前段MIX写；
各段输出token范围互斥。末态发布必须先完成完整DMA，再到全局barrier。

## 可达性及验证

此路线用冗余前缀重算换更多时间轴并行，不承诺1.8。Prepare全T落GM和阶段间排空是
明确成本；先实测完整实现，再判断是否需要流式Prepare/递推重叠。绝不能用仅缓存
H-only的分段倍速宣称FULL收益，也不能因阶段能力测试收益不足直接否定完整方案。

先H4短dense，验证factor字节、推测到真实修复、匹配位置和fallback；定向包括弱gate、
正负零、1/2/3/5/9 chunks、多次checkpoint/flag回绕、非零初态、varlen。
新调度必须全部输出/末态与准确baseline逐uint8比较，再做原FP64/mixed。最终八项fresh，
同session A/B/A和反向完整P/H/F统计，保留raw与PID。失败候选维持opt-in，回退cases.json。

当前仅为设计，不表示实现、精度或任何达标结果已经完成。
