# Dense候选：独立分配AIC/AIV职责，保留原Native数学

状态：后续完整架构设计，尚未实现、未编译、没有NPU结果。不把cu两项的收益移植到此方案。
当前dense最好仍H4 V13约1530us、H8 Native约1840us。完整WU/GlobalWU虽然精度过，但均慢；
更多AIV或更深前看本身不能代表净收益。优先继续H8 cu完整验收，然后实现此方案的全部路径。

## 一个主要结构变量

目标是在保持每条H链驻留L1的同时，为更多value band提供在线因子。
AIC仍分P个score生产核和C个状态消费核；AIV独立分工：

| 所在MIX | AIC | AIV0 | AIV1 |
|---|---|---|---|
| P个生产MIX | 仅原S0 score | 完整Prepare/Solve | 完整Prepare/Solve |
| C个消费MIX | 原Native D/E/Gamma/Y/Delta/H/O | 完整Prepare/Solve | 两次16行，生成完整32行Corr |

P+C=20；S0 AIV数=2P+C=40-C，Corr AIV数=C，合计40。
主配置H8 value64或H4 value32均C16/P4，24个S0 AIV和16个Corr AIV。
可先同几何H8 value128/C8/P12验证，再只改变band数；不能仅测一半就否定完整C16方案。
与WU路线不同，此处不增加W/U产品，仍Y=BF16(M @ BF16(beta*(V-D)))，D桥接按原case保留。
不搬移H到GM，不以每chunk状态交接换核；初版只支持dense、零初态、目标原属性，其他正确回退。

## 供给、同步及信用

S0 AV worker编号：生产MIX的2g+lane，消费MIX的2P+(g-P)，仅lane0参与；
任务f=worker+(40-C)*n，head=f%H，chunk=f/H。每head四槽，slot=chunk%4，epoch=chunk/4+1。
重用前等齐该head所有band的Free。原Gate/Norm/因子与Gamma全部在线产生；
调用SignalScoreReady=false的原因子模板，不发无人读取的hardware flag。

复用原GM epoch空间：Factor偶数位为真实因子/metadata退休，Score使用Solve奇数位，
最终M/A使用Solve偶数位，Gamma另有每head/slot epoch。Score AIC只等Factor，FIX_S后发Score，
立即处理下一真实任务，不等WU/不存在的输入。S0 AV在score后用原Solve32写M/A并MTE3_S退休。
所有本地UB只承担一种固定AV职责，无需保存S0中间量穿过Corr任务。

消费AIC按原顺序等待Factor、生成D、真实FIX_S后发该consumer的Dready；继续E/Gamma以隐藏Corr。
专用Corr AIV先等Dready，再做两个16行半块，原V/Beta/D读取及Corr写入全部退休后发布CorrReady。
AIC等原M/A和完整CorrReady，继续原Y/Delta/状态与输出。Free仍在最后一次record MTE2_S后释放，
完整CorrReady也证明唯一AV的两半metadata读者已经退休。下一D不会覆盖上次AV未读完的D。

新增Dready/CorrReady各C个128B隔离epoch，放在identity后，真实workspace增加2*C*128B。
使用GM retirement epoch避免向两个AV广播D flag而让S0 AV积累未消费计数。没有逐chunk全局barrier。
四槽前四chunk不用Free，等待链Free->Factor->Score->M/A、D->Corr->Y->Free闭合；
当前Corr AV不等待任何S0未来槽，S0 AV阻塞不会占据Corr执行者。

## 初态、末态和内存

初版零初态由Corr AV循环两个64行半块写每consumer scratch，原起始SyncAll后AIC读取。
不生成或上传任何CPU产品。每条链仍原144KiB L1布局及L0 ping/pong；value32/64仅缩小有效列。
S0 AV沿原188KiB UB，Corr AV沿原80KiB UB，分属不同AV；不叠加成超限UB。
value32新增CorrectValues16Batch32须严格复制原64列数学，用32 mask/16 repeats及4-block行stride，
确认beta行广播、32B对齐和BF16舍入，再经真实完整FP64/strict对照验收。

export=true时AIC最后BF16态写scratch，全20MIX结束SyncAll后Corr AV两半转FP32散写原final。
模型export=false不写辅助态、不增加尾barrier。输出、全部H历史和真实T不截断。

## 实测闭环

独立私有entry/源码、关闭后保留已验对象。先32/672边界，再H8/H4完整短dense原FP64/mixed、
poison/finite与同数学Native严格uint8，审计真实Gamma/metadata；再Task-only A/B/A+C64及反向。
必须完成供给、score、Corr、H/O和可选导出后才判断整体收益。若慢，采本路径真实局部退休诊断，
再判断是供给、单AV Corr、GM轮询或状态链限制；不能套用旧WU的等待占比或静态核数作速度。
完成短模型后再长和最后fresh八项/实际路由/正式ATK。目标仍八项各1.8，不以四个cu代替dense。
