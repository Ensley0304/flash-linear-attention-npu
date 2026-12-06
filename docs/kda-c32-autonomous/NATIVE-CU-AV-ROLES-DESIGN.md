# H8 cu：32个S0 AIV与8个Corr AIV

设计依据：完整CuPair的H8短模型原精度/strict过，但Task2892us，慢于Native对照1835us。
有效本核诊断中，生产AIV等待Free仅7.01%；消费Cube等待Factor约57.27%、等待Solve约18.60%，
Corr退休等待约11.31%。局部elapsed不能相加成硬下界，AV剩余时间也不是纯计算。
这些数据支持优先验证S0供给能力。此新路径尚无NPU结果，不继承H4两项的1.8结论。

## 全部职责和数学

4个AIC仅算原score，16个AIC递推：8条最长seq2、8条seq0+seq1。
32个AIV独立做完整Prepare/Gamma/Solve，8个AIV各服务同一head的长/短两个消费者，
用两个16行半块生成每个任务的完整32行Corr。总计20AIC/40AIV，仍一次真实FULL MIX。
保留原Native D/E/Gamma/M/A/Y/Delta/H/O数学和BF16舍入，不增加W/U产品，不搬移中间H。

S0 AV编号：score MIX的2g+lane，消费MIX的AIV0为8+ordinal，
后八个消费MIX的AIV1为24+(ordinal-8)。前八个消费MIX的AIV1只做Corr。
S0任务f=worker+32*n；score AIC任务f=group+4*n。CuSplitSchedule从开头交错16条流，
短流结束后压紧8条长尾；24个seq/head任务各有4槽，metadata及ready/free代际互不混用。

## 全部交接和生命周期

原FactorEpoch偶数位为真实因子退休；Solve奇数位为score FIX_S退休；
Solve偶数位为M/A MTE3_S退休；Gamma保留独立task/slot epoch。
调用原因子模板SignalScoreReady=false，不发无人读取的hardware flag。
S0 AV整块处理，不与Corr复用同一UB；Free等该task最后读者真正退休。

消费AIC写D，经FIX_S后发布自身Dready(step+1)，继续原E/Gamma。
Corr AV轮询本head的长/短两条Dready，只处理实际已就绪者，不能阻塞另一条可运行的流；
两个16行半块的meta/V/D读取及Corr写入全部退休后发布CorrReady。
AIC等原M/A及完整CorrReady，按原Y/Delta/输出与L1状态推进。Free在全部record MTE2_S后发布，
完整CorrReady同时证明唯一AV的两半metadata读者已退休。
新增Dready/CorrReady各16个128B隔离epoch。没有逐chunk全局barrier。

## 初态、导出与实际内存

初版H8、3段、零初态、单value band128、原固定属性。每consumer初态区仍scratch[148,180)KiB，
每次cu边界只重载同一不变零态。export=true的各seq末BF16态写scratch[seq*32KiB]，
在各自最后读者结束后复用D/Corr区；这些流结束后不会再读被覆盖的D/Corr。
全核结束SyncAll后，Corr AV按真实seq/head导出FP32。模型export=false无快照写、无尾barrier。

24*724KiB因子槽、16*180KiB scratch、24*(3648+512)bytes flags/Gamma、32KiB identity，
再加2*16*128B ready，workspace=20878848bytes，必须由builder和validator核对。
S0 AV沿188KiB UB，Corr AV沿80KiB UB，分属不同AV。H始终原144KiB L1驻留。

## 完整门禁

先共享CuSplitSchedule CPU唯一覆盖/逆映射/单调性，再完整编译全部职责。
先224奇数cu和672槽回绕，再原H8短模型CPU FP64/mixed、poison/finite、strict Native对照，
实际三段末槽Gamma审计，随后Task-only A/B/A+C64与反向。最后长模型和fresh八项/实际路由/ATK。
性能不从未实现的半套或旧CuPair数据外推；若慢，保留原快路径并定位本实现真实等待。

## V1实际结果

完整H8 cu 4score AIC/16state AIC、32独立S0 AIV/8Corr AIV，全部原始在线Prepare/score/solve/原Y/Gamma/Delta/全部history输出。224、672和原16384均原CPU FP64/mixed、poison/finite、strictNative输出和辅助态、实际每seq末槽Gamma审计通过。

原guard通过Task正向1794.540us/C64完整2790.660us=1.555084×；反向1792.540/1794.480us，C64完整2785.340us=1.553851/1.552171×。同轮Native对照约1836–1839us，净改善约2.3–2.5%，仍未到1.8；未外推长case，未切换公开路由。workspace20878848bytes。后续诊断源码与本次trace-off V1按各自frozen-source区分，不能用新文件SHA冒充旧原始源码。

后续V2增加独立20 AIC/40 AIV共60行、每行8个128B隔离uint64局部诊断，额外60KiB。完整模型速度仍只认trace-off。关闭诊断对象须逐字节等已验V1；诊断原精度、实际捕获窗口原PID守卫必须分别通过。
