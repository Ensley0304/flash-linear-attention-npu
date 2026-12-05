# 可调消费者数量的完整在线流水

这是私有 raw14 MIX 候选 V14，尚无模型性能结论。H8 的固定双 head 波前虽然优于
初版双 head，但只有四个 consumer，仍慢于八个单 head。新的单一结构变量是把真实
head/band 的状态依赖和物理 consumer 分开，允许六个 consumer、十四个 producer。
H4 则可用八条 V64 逻辑链，并保留 V13 已验证的生产端批处理。

每个 consumer 的第 n 个作业编号 j=group+C*n，logical=j%(H*Bands)，
chunk=j/(H*Bands)。投影最多提前两个作业，L0C 保留两份 E；V64 可同时保留两份
Gamma 状态累加，V128 在 Finish 才做相应 Gamma。每个输出元素只有一个作业负责。

跨组状态通过真实 BF16 GM 传递，再由 Cube 直接搬入 L1，保持原舍入位置；这不是
纯片上驻留方案。每条逻辑链只需一个 128×Columns BF16 状态以及独占 128B 的
HReady epoch。额外 GM 状态传输和标量轮询成本必须包含在 FULL 实测中。
消费者仍在线读取原始 V/beta、计算 Corr/M/Y、Gamma/Delta 和 O，producer 完整生成
Prepare/Score/Solve/Gamma。没有 CPU 产品、提前生成的 factors 或多次 launch 拼接。

状态发布必须经过 FIX_S，才写 HReady=chunk+1 并执行 DDR barrier；FIX_M 或
FIX_MTE2 不代替标量发布栅栏。Project 等 HReady>=chunk 后读状态；cu 起始则先等
前一序列完成，两 AIV 各写半块零并发 flag4，Cube 收齐后读零状态。辅助末态在序列
末经 flag5 交给 AIV 导出；AIV 的 MTE3 真退休后用 flag6 确认，Cube 才发布下一 epoch，
防止下一组覆盖/清零尚在导出的状态。原始 Free/factor/solve/Gamma 四槽协议保持。

约束 0<C<逻辑链数，禁止等于链数。对最早尚未完成的全局作业 j，其组为了投影
后继可能等待 j+C；该作业的前驱 j+C-L<j，因 C<L 已完成，故两作业投影调度不会
形成 HReady 等待环。每条链的 chunk 严格顺序；作业不足两项时不执行第二次投影。
首次初始化按 logical 而非 consumer 角色分配给物理组，在全局 SyncAll 前闭合所有
状态和 epoch，避免角色变化漏初始化。

先 32/672 边界及完整短模型对已验证统一 V10 逐 uint8，再原 CPU FP64/mixed、
poison/finite、任务只计时的同 context 配对；然后做奇数 cu、长模型及所需全部 case。
V14 的私有 builder 追加准确的 HReady workspace 大小，未切换生产路由。

V14 已过32/672及H8完整短模型的原FP64/mixed、poison/finite、strictV10；首轮性能
foreign guard拒绝。审查发现，阻塞式提前两项投影虽有进展保证，却可能让已有可完成
作业等待未来链，增加关键路径。V15 保持C6/P14、相同状态/算术/发布，仅将lookahead改为
就绪检查：下一链HReady、Factor和Gamma已到期才提前投影，否则先完成当前作业。
跨cu边界不做可选提前投影，避免AIV等待当前辅助态导出、Cube又等未来reset的环。
V15已完成 H8/H4 V64 短模型及奇数cu原精度/严格驻留字节检查。card0/chip0 新鲜同context
task-only守卫通过：H8 FULL=2697.940µs，驻留对照1847.880/1848.800µs，完整倍率1.116607；
H4 FULL=2367.400µs，V13对照1533.980/1532.460µs，完整倍率1.004891。都明显慢，不采用。
该结果不能单独区分GM传输、轮询和调度关键路径成本，不能未经profiling就给出占比。
V14首轮性能被foreign拒绝，未为它报accepted倍率。完整冻结源码、对象、输出及raw
profile在round-13包，下一优先有独立CPU可行性证据的完整W/U+Gamma组合。
