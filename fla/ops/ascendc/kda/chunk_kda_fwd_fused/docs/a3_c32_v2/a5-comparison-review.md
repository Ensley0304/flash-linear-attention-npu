# 当前C32方案与A5已实现路径对照审查

2026-12-01。审查基线：docs/design.md V1、四个模型case；参考A5源码gdn-cp-main b517e2cd。此次不修改已确认stage方案，不把A3容量/GM通路差异列为设计缺陷。

## 必须先解决

### P1：metadata双槽使提前S0存在未建模依赖

设计2.3规定S0产出beta/gamma驻留到S4/S7，只有两代；c(j+2)的S0写相同bank必须等待cj的S7读完gamma。图和调度器未加入这条边，因此某些提前S0不合法。不是总容量问题，而是两代所有权问题。A5将beta/gamma放入其确定的缓冲/同步链，并由copy_l1_to_ub_gamma消费；不能机械复制到A3，但必须有等价完整生命周期。

建议：先补meta FREE使图正确，再明确是否采用小量GM中转（所有head统一策略、计入额外读写）。不能把多出的几KiB空闲自动解释为允许第三份同语义数据。

### P1：S2跨AIV分工与36KiB工作集尚无算法证明

A5 Prepare阶段按subid处理配对的不同32-token chunk。证据：vec.h:599的row_base含chunk_size*subid，:3259的M在L1按chunk_size*chunk_size*sizeof(T)*subid偏移；vec_tril_inv:3103调用inv1、inv2处理完整矩阵。它并非简单的“两个AIV各独立求一张逆矩阵的一半行”。

当前图两条S2同chunk镜像，文档尚未定义半行之间如何交换依赖。若两者各求完整逆矩阵再各写半行，虽可实现但重复计算/读取须明确预算；不应误称复刻A5。

建议：评估Prepare配对chunk owner、FwdH仍双AIV切片的分阶段映射，或给出完整的协作求逆算法。改变AIV映射必须重算单AIV S0/S2峰值，不能维持180KiB结论不变。

## 优先性能改进

### P2：E/Z分别落GM再Vector相加，丢失A5的L0C累加复用

证据：matmul.h:273计算D和E；chunk_kda_fwd_32.h:250/252的qds1_c_slot和out1_c_slot均为1；matmul.h:323附近mmad_acc直接在out_l0c上累加A@Y。即先保存E，后计算E+A@Y，非先分别输出两个矩阵再做Vector Add。

当前E/Z各16KiB，每项写GM及读UB，共64KiB/chunk，再写最终BF16 O8KiB。若L0C保留E并累加局部项后直接Fixpipe输出O，E/Z两路中转理论可省64KiB/chunk；若仍需输出进Vector做其他处理，实际节省应重新计账，不能宣称全省。

可行性：A3支持矩阵累加这一方向不是A5专属；但A3只有128KiB L0C，必须重新分配E长驻槽、Delta以及其他结果。保留两份E各16KiB共32KiB后，不能再无条件保留两份64KiB Delta。应按活跃依赖证明只需一个Delta槽时使用64KiB，或选择其他布局；这是待验证候选，不是已通过优化。

此变更可能消除/改变S9以及E驻留UB区，属于功能stage执行位置变更，需新版本评审；不能在保持文档声称“原样S8/S9”时暗改。

### P2：把任何L0C结果都当作64KiB owner，过度限制并发

当前两个通用64KiB槽合计占满128KiB。实际单份score各4KiB、D/E/Z/Y FP32各16KiB、Delta64KiB。A5按具体结果与生命周期编排槽位；当前分配为简化图做了过强限制，可能出现有空闲字节却不能发布小结果的假气泡。

建议按tensor尺寸与生命周期静态分区，评估E16/32KiB驻留、小结果区和Delta区，不做运行时位置移动。每个tensor最多两代不等于所有tensor各自必须占满两份最大64KiB。

### P2：S3/S8a重复装state到L0B，S6/S8b重复装Y

A5 matmul_kplus_qplus_score_a在同一份s_l0b上先做Kplus@state再做Qplus@state；matmul_iter_out_a将Y分块后用于输出累加和Delta乘法。

当前每个Cube stage拥有独立输入加载动作，优先释放后再重新装入，缺少跨相邻消费者的L0复用。state为32KiB，Y8KiB，仍应考虑保留至两次矩阵乘完成。stage功能编号可以保持不同，只需显式多消费者引用，不要求混合stage类型。

建议优先评估不延迟递推的相邻调度与共同操作数复用。不能只为了省一次MTE1而推迟state关键路径，也不能让晚发S8a长期锁住state。

## 与A5不同但当前不能直接判错

- 整块Delta到齐后S7：比A5 partial/final更新粗，但这是用户当前明确选择；列为后续可选优化，不能当作无条件应修改项。
- UB双工作槽与预取限流：保守但可控制容量；应在精确所有权闭环后测量，不能据空白格就认定低效。
- CG1按head分核：与递推一致，H4/H8只有4/8个AIC工作组。属于性能可达性风险，不是A5源码对比就能证明应当改成多head；合并更多head到同核反而可能减少工作组数。
- group4跨组流水、Y驻L1、BF16 state双份这几个方向合理，建议保留。

## 文档一致性问题

最新范围为H4/8 × T16K/128K。正文仍有N4、S1K的旧推导，虽顶部标记历史口径，正式设计应彻底替换：H8时Nwork=8，workspace=3152KiB；H4为1576KiB。旧生命周期与流程未证实前，“180KiB”只能是预算，不是设计通过。

## 推荐处理顺序

1. 先修metadata FREE和S2任务映射，建立真实可执行的依赖和空间方案。
2. 再重排L0C，优先评估E常驻+Cube累加；同时考虑state/Y的L0输入复用。
3. 不引入部分Delta发布，先测整块方案的真实收益。
4. 按四个case同口径测量，保持CP和state合同，不能用图形饱满代替2×验收。

所有条目为源码静态审查；未测目标机，无新性能结论。主设计未自动采用以上变更。
